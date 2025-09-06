#!/usr/bin/env python3
"""
Inference with BERT Retrieval + LLM Chooser (Deterministic)

What you get:
- Train-set retrieval using BERT embeddings (Sentence-Transformers)
- Optional FAISS for fast ANN (falls back to NumPy cosine)
- Canonical label normalization + fuzzy snapping
- Candidate dedup + generic-bucket downweighting
- Confidence-margin fallback before asking the LLM
- LLM "index-only" chooser with lenient parsing (Unsloth Llama-3 8B 4-bit)
- Tight clinical summary extraction and cleaning
- Full debug prints and JSON output

Inputs (defaults via env or CLI args):
  INFER_INPUT  = test_qa_format_clean.jsonl
  INFER_TRAIN  = train_qa_format_clean.jsonl
  INFER_OUTPUT = diagnosis_predictions_bert_llm.json
  INFER_MAX_SAMPLES = 50 (debug default)

Usage:
  python inference_knn_bert_llm.py
  # or override:
  INFER_INPUT=val_qa_format_clean.jsonl INFER_MAX_SAMPLES=200 python inference_knn_bert_llm.py
"""

import os
import re
import gc
import json
import time
import math
import difflib
import torch
import numpy as np
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Set
from collections import defaultdict, Counter

# -------------------- Optional deps detection --------------------
try:
    import faiss  # type: ignore
    _FAISS_OK = True
except Exception:
    _FAISS_OK = False

try:
    from sentence_transformers import SentenceTransformer
    _ST_OK = True
except Exception as e:
    print("⚠️  sentence-transformers not available:", e)
    _ST_OK = False

try:
    from unsloth import FastLanguageModel
    _UNSLOTH_OK = True
except Exception as e:
    print("⚠️  Unsloth not available:", e)
    _UNSLOTH_OK = False

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------- Normalization helpers --------------------
def _normalize_spaces(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())

def canonicalize_label_text(s: str) -> str:
    """Lightweight canonicalization for CCS-like labels."""
    if not s:
        return ""
    x = _normalize_spaces(s).lower()

    # Tiny synonym table (extend as needed)
    synonyms = {
        "mi": "acute myocardial infarction",
        "ami": "acute myocardial infarction",
        "heart attack": "acute myocardial infarction",
        "chf": "heart failure",
        "septicemia": "septicemia (except in labor)",
        "uti": "urinary tract infections",
        "copd": "chronic obstructive pulmonary disease and bronchiectasis",
        "stroke": "cerebrovascular disease",
        # frequent pluralization/variants consolidation
        "diabetes mellitus with complication": "diabetes mellitus with complications",
    }
    return synonyms.get(x, x)

def snap_to_canonical_set(label: str, canon: Set[str], cutoff: float = 0.85) -> str:
    """Snap label (after canonicalize_label_text) to a canonical set using fuzzy match."""
    lab = canonicalize_label_text(label)
    if not lab:
        return ""
    if lab in canon:
        return lab
    if canon:
        m = difflib.get_close_matches(lab, list(canon), n=1, cutoff=cutoff)
        if m:
            return m[0]
    return lab

def load_canonical_label_set_from_jsonl(path: str) -> Set[str]:
    labels = set()
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    tgt = canonicalize_label_text(obj.get("target_diagnosis", ""))
                    if tgt:
                        labels.add(tgt)
                except Exception:
                    pass
    return labels

# -------------------- Clinical summary extractor --------------------
CLINICAL_KEYS = (
    "chief complaint", "history of present illness", "hpi", "physical exam",
    "examination", "pertinent results", "labs", "laboratory", "imaging",
    "medications", "allergies", "symptoms", "presents", "admits"
)

QUESTIONY = re.compile(r"\b(what\s+is|what\s+would|diagnos\w+|case\s+question|prompt)\b", re.I)

PRIORITY_TOKENS = (
    "labs", "laboratory", "imaging", "ct ", "mri", "x-ray", "troponin",
    "wbc", "white blood", "ef", "ejection fraction", "ecg", "st elevation",
    "nitrite", "leukocyte esterase", "culture", "creatinine", "bilirubin",
)

def extract_clinical_summary(user_text: str, max_lines: int = 8, max_chars: int = 1000) -> str:
    if not user_text:
        return ""
    txt = user_text.strip()

    # Un-markdown
    txt = re.sub(r'\*\*([^*]+)\*\*', r'\1', txt)
    txt = re.sub(r'\*([^*]+)\*', r'\1', txt)

    lines = [l.strip().rstrip(":") for l in txt.splitlines() if l.strip()]
    keep = []

    for line in lines:
        L = line.lower()
        # skip question/instruction/meta
        if QUESTIONY.search(L):
            continue
        if any(h in L for h in ("discharge", "disposition", "follow-up", "instructions", "assessment and plan", "plan:")):
            continue
        # keep clinically useful lines
        if any(k in L for k in CLINICAL_KEYS):
            clean_line = re.sub(r'^[*#\-\s]+', '', line)
            if len(clean_line) > 5:
                keep.append(clean_line)

    if not keep:
        # fallback to first informative lines
        for line in lines[:10]:
            if len(line) > 10 and not line.startswith(('===', '---', '***')):
                keep.append(line)

    # prioritize concrete evidence lines first
    prioritized = [l for l in keep if any(tok in l.lower() for tok in PRIORITY_TOKENS)]
    ordered = prioritized + [l for l in keep if l not in prioritized]
    summary = "\n".join(ordered[:max_lines])[:max_chars]
    summary = re.sub(r'\n\s*\n', '\n', summary)
    return summary

# -------------------- Embedding model --------------------
DEFAULT_ST_MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",         # fast, common
    "BAAI/bge-small-en-v1.5",                         # strong small bi-encoder
]

class Embedder:
    def __init__(self, model_name: Optional[str] = None, device: str = DEVICE):
        if not _ST_OK:
            raise RuntimeError("sentence-transformers is required for BERT embeddings.")
        name = model_name or DEFAULT_ST_MODELS[0]
        try:
            self.model = SentenceTransformer(name, device=device)
        except Exception:
            # fallback to next model if first fails
            fallback = DEFAULT_ST_MODELS[1] if name != DEFAULT_ST_MODELS[1] else DEFAULT_ST_MODELS[0]
            self.model = SentenceTransformer(fallback, device=device)

    def encode(self, texts: List[str], batch_size: int = 64, normalize: bool = True) -> np.ndarray:
        embs = self.model.encode(texts, batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=normalize)
        return embs.astype(np.float32)

# -------------------- Train index builder --------------------
GENERIC_DOWNWEIGHTS = (
    "signs and symptoms",
    "encounter for observation",
    "screening and history of",
    "unspecified",
    "aftercare",
    "ill-defined",
)

class TrainIndex:
    """
    Build & cache train-set embeddings + normalized labels.
    Provides neighbor retrieval and candidate aggregation.
    """
    def __init__(self, embedder: Embedder, cache_prefix: str = "train_index_bert"):
        self.embedder = embedder
        self.cache_prefix = cache_prefix
        self.train_embs: Optional[np.ndarray] = None
        self.train_labels: List[str] = []
        self.train_ids: List[Tuple[int, int]] = []  # (subject_id, hadm_id)

    def _cache_paths(self):
        return (f"{self.cache_prefix}.npz", f"{self.cache_prefix}.meta.json")

    def load_or_build(self, train_jsonl: str) -> None:
        npz_path, meta_path = self._cache_paths()
        if os.path.exists(npz_path) and os.path.exists(meta_path):
            try:
                data = np.load(npz_path)
                self.train_embs = data["embs"]
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                self.train_labels = meta["labels"]
                self.train_ids = [tuple(x) for x in meta["ids"]]
                print(f"✓ Loaded cached train index: {self.train_embs.shape[0]} items")
                return
            except Exception as e:
                print("⚠️  Failed to load cached index, rebuilding:", e)

        # Build from scratch
        print("📦 Building train index (this may take a while)...")
        texts, labels, ids = [], [], []
        with open(train_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                # take first user message content
                user_text = ""
                for m in obj.get("messages", []):
                    if m.get("role") == "user":
                        user_text = m.get("content", "")
                        break
                if not user_text:
                    continue
                summary = extract_clinical_summary(user_text)
                if not summary:
                    continue
                tgt = canonicalize_label_text(obj.get("target_diagnosis", ""))
                if not tgt:
                    continue
                texts.append(summary)
                labels.append(tgt)
                ids.append([int(obj.get("subject_id", 0)), int(obj.get("hadm_id", 0))])

        if not texts:
            raise RuntimeError("No usable training items found to build index.")

        embs = self.embedder.encode(texts, batch_size=128, normalize=True)
        self.train_embs = embs
        self.train_labels = labels
        self.train_ids = [tuple(x) for x in ids]

        # Cache
        np.savez_compressed(npz_path, embs=embs)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({"labels": labels, "ids": ids}, f)
        print(f"✓ Train index built: {len(labels)} items. Cached to {npz_path}")

    def _cosine_topk(self, q: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return (indices, scores) of top-k by cosine similarity using NumPy."""
        sims = (self.train_embs @ q)  # since both normalized
        if k >= len(sims):
            idx = np.argsort(-sims)
        else:
            idx = np.argpartition(-sims, k)[:k]
            idx = idx[np.argsort(-sims[idx])]
        return idx, sims[idx]

    def retrieve_neighbors(self, query_text: str, topk: int = 128) -> Tuple[List[int], List[float]]:
        if self.train_embs is None:
            raise RuntimeError("Train index not built.")

        q = self.embedder.encode([query_text], batch_size=1, normalize=True)[0]
        if _FAISS_OK:
            # Build a tiny in-memory index on the fly (or you can persist a FAISS index)
            index = faiss.IndexFlatIP(self.train_embs.shape[1])
            index.add(self.train_embs)
            scores, idx = index.search(q.reshape(1, -1), min(topk, self.train_embs.shape[0]))
            return idx[0].tolist(), scores[0].tolist()
        else:
            idx, scores = self._cosine_topk(q, min(topk, self.train_embs.shape[0]))
            return idx.tolist(), scores.tolist()

    def aggregate_candidates(self, neighbor_idx: List[int], neighbor_scores: List[float], topk_labels: int = 30) -> Tuple[List[str], List[float]]:
        tally = defaultdict(float)
        for i, sc in zip(neighbor_idx, neighbor_scores):
            lab = self.train_labels[i]
            w = float(sc)
            # penalize generic buckets
            if any(g in lab for g in GENERIC_DOWNWEIGHTS):
                w *= 0.6
            tally[lab] += w

        ranked = sorted(tally.items(), key=lambda z: z[1], reverse=True)
        labels = [lab for lab, _ in ranked[:topk_labels]]
        weights = [w for _, w in ranked[:topk_labels]]
        return labels, weights

# -------------------- LLM "index-only" chooser --------------------
INFERENCE_INSTRUCTION = (
    "You are a physician. Choose the single best primary discharge diagnosis category from OPTIONS for the clinical case. "
    "Reply with the INDEX NUMBER only (e.g., 7). Do NOT write any words."
)

class LLMChooser:
    def __init__(self, model_name: str = "unsloth/llama-3-8b-bnb-4bit", device: str = DEVICE):
        if not _UNSLOTH_OK:
            raise RuntimeError("Unsloth is required for the LLM chooser.")
        self.device = device
        self.model, self.tok = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=4096,
            dtype=None,
            load_in_4bit=True,
            device_map="auto",
        )
        FastLanguageModel.for_inference(self.model)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model.eval()
        torch.set_grad_enabled(False)

    def choose_index(self, case_text: str, options: List[str]) -> Optional[int]:
        if not options:
            return None
        numbered = "\n".join(f"{i+1}. {o}" for i, o in enumerate(options))
        prompt = (
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n"
            f"{INFERENCE_INSTRUCTION}"
            "<|eot_id|><|start_header_id|>user<|end_header_id|>\n"
            f"CLINICAL CASE:\n{case_text}\n\nOPTIONS:\n{numbered}\n\n"
            "Answer with the index number only:\n"
            "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n"
        )
        inputs = self.tok(prompt, return_tensors="pt", truncation=True, max_length=3072)
        if self.device == "cuda":
            inputs = inputs.to("cuda")
        with torch.no_grad():
            out = self.model.generate(
                input_ids=inputs.input_ids,
                max_new_tokens=12,
                temperature=0.0,
                do_sample=False,
                top_p=1.0,
                pad_token_id=self.tok.eos_token_id,
                repetition_penalty=1.02,
            )
        gen = out[0][inputs.input_ids.shape[1]:]
        raw = self.tok.decode(gen, skip_special_tokens=True).strip()
        # forgiving number capture
        m = re.search(r"(\d{1,3})", raw)
        if not m:
            return None
        idx = int(m.group(1))
        if 1 <= idx <= len(options):
            return idx - 1
        return None

# -------------------- Orchestrator --------------------
class InferenceSystem:
    def __init__(self,
                 train_jsonl: str,
                 embed_model: Optional[str] = None,
                 cache_prefix: str = "train_index_bert",
                 use_llm: bool = True):
        self.embedder = Embedder(embed_model)
        self.index = TrainIndex(self.embedder, cache_prefix=cache_prefix)
        self.index.load_or_build(train_jsonl)
        self.canon_labels = load_canonical_label_set_from_jsonl(train_jsonl)
        self.use_llm = use_llm and _UNSLOTH_OK
        self.chooser = LLMChooser() if self.use_llm else None

    @staticmethod
    def _dedup_candidates(cands: List[str]) -> List[str]:
        seen = {}
        for c in cands:
            k = canonicalize_label_text(c)
            if k not in seen:
                seen[k] = c  # keep original surface
        return list(seen.values())

    @staticmethod
    def _prefer_specific(labels: List[str], weights: List[float]) -> Tuple[List[str], List[float]]:
        """Pull a specific label into rank-1 if it's very close to a generic #1."""
        if not labels:
            return labels, weights
        def is_generic(s: str) -> bool:
            L = s.lower()
            return any(g in L for g in GENERIC_DOWNWEIGHTS)
        best = 0
        for i in range(min(5, len(labels))):
            if not is_generic(labels[i]):
                # if this is nearly tied with #1, promote it
                if weights[i] >= 0.95 * weights[best]:
                    best = i
                    break
        if best != 0:
            labels[0], labels[best] = labels[best], labels[0]
            weights[0], weights[best] = weights[best], weights[0]
        return labels, weights

    def predict_one(self, obj: Dict, sample_id: int) -> Dict:
        # extract user text
        user_text = ""
        for m in obj.get("messages", []):
            if m.get("role") == "user":
                user_text = m.get("content", "")
                break
        summary = extract_clinical_summary(user_text)

        # retrieve neighbors and aggregate candidates
        n_idx, n_scores = self.index.retrieve_neighbors(summary, topk=128)
        labels, weights = self.index.aggregate_candidates(n_idx, n_scores, topk_labels=40)
        labels, weights = self._prefer_specific(labels, weights)

        # dedup + trim
        labels = self._dedup_candidates(labels)[:30]
        weights = weights[:len(labels)]

        # margin fallback (kNN wins if clearly ahead)
        final_label = ""
        method = "none"

        if len(weights) >= 2 and weights[0] >= 1.35 * max(weights[1], 1e-6):
            final_label = labels[0]
            method = "knn_margin"
        else:
            if self.use_llm and self.chooser is not None and labels:
                pick = self.chooser.choose_index(summary, labels)
                if pick is not None:
                    final_label = labels[pick]
                    method = "llm_knn_index"
            # fallback
            if not final_label and labels:
                final_label = labels[0]
                method = "fallback_topcand"

        # normalize + snap to canonical train set
        pred_norm = snap_to_canonical_set(final_label, self.canon_labels, cutoff=0.85)
        tgt_raw = obj.get("target_diagnosis", "")
        tgt_norm = snap_to_canonical_set(tgt_raw, self.canon_labels, cutoff=0.85)

        return {
            "idx": sample_id,
            "subject_id": obj.get("subject_id"),
            "hadm_id": obj.get("hadm_id"),
            "predicted_raw": final_label,
            "predicted_norm": pred_norm,
            "target_raw": tgt_raw,
            "target_norm": tgt_norm,
            "method": method,
            "neighbors_used": len(n_idx),
            "timestamp": datetime.now().isoformat(),
        }

# -------------------- Evaluation --------------------
def simple_overlap_sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    A, B = set(a.split()), set(b.split())
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)

def evaluate(results: List[Dict]) -> Dict:
    exact = partial = none = 0
    for r in results:
        pred = r.get("predicted_norm", "")
        tgt  = r.get("target_norm", "")
        if pred and tgt and pred == tgt:
            exact += 1
        elif pred and tgt and simple_overlap_sim(pred, tgt) > 0.7:
            partial += 1
        else:
            none += 1
    total = len(results)
    stats = {
        "exact": exact,
        "partial": partial,
        "none": none,
        "total": total,
        "exact_pct": 100.0 * exact / total if total else 0.0,
        "partial_pct": 100.0 * partial / total if total else 0.0,
    }
    return stats

# -------------------- Main --------------------
def main():
    input_jsonl  = os.environ.get("INFER_INPUT",  "test_qa_format_clean.jsonl")
    train_jsonl  = os.environ.get("INFER_TRAIN",  "1000test_qa_format.jsonl")
    output_json  = os.environ.get("INFER_OUTPUT", "diagnosis_predictions_bert_llm.json")
    max_s_env    = os.environ.get("INFER_MAX_SAMPLES", "1000")
    use_llm_env  = os.environ.get("INFER_USE_LLM", "true").lower() == "true"

    try:
        max_samples = int(max_s_env) if max_s_env else None
    except ValueError:
        max_samples = 50

    print("🏥 BERT kNN + LLM Index Chooser")
    print("=" * 60)
    print(f"Input JSONL:      {input_jsonl}")
    print(f"Train JSONL:      {train_jsonl}")
    print(f"Output JSON:      {output_json}")
    print(f"Max samples:      {max_samples if max_samples else 'All'}")
    print(f"Use LLM chooser:  {use_llm_env and _UNSLOTH_OK}")
    print(f"Device:           {DEVICE}")
    print(f"FAISS available:  {_FAISS_OK}")
    print()

    if not os.path.exists(input_jsonl):
        print(f"❌ Input file not found: {input_jsonl}")
        files = [f for f in os.listdir(".") if f.endswith(".jsonl")]
        if files:
            print("Available JSONL files:")
            for f in files:
                print("  -", f)
        return
    if not os.path.exists(train_jsonl):
        print(f"❌ Train file not found: {train_jsonl}")
        return

    # Build system (loads/creates train index, loads LLM if enabled)
    t0 = time.time()
    system = InferenceSystem(train_jsonl=train_jsonl, cache_prefix="train_index_bert", use_llm=use_llm_env)
    print(f"✓ System initialized in {time.time()-t0:.1f}s\n")

    # Load input
    with open(input_jsonl, "r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f]
    if max_samples:
        items = items[:max_samples]
        print(f"Limiting to {len(items)} samples.\n")

    results = []
    method_counts = Counter()

    t1 = time.time()
    for i, obj in enumerate(items):
        out = system.predict_one(obj, i)
        method_counts[out["method"]] += 1
        results.append(out)

        if (i + 1) <= 20 or (i + 1) % 10 == 0:
            print(f"[{i+1:3d}/{len(items):3d}] {out['predicted_norm'] or '(empty)'}  ← {out['method']}")

        if (i + 1) % 5 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Evaluate
    stats = evaluate(results)

    # Save
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump({
            "results": results,
            "stats": stats,
            "method_counts": dict(method_counts),
            "config": {
                "input": input_jsonl,
                "train": train_jsonl,
                "max_samples": len(items),
                "use_llm": bool(system.use_llm),
                "faiss": _FAISS_OK,
                "device": DEVICE,
            }
        }, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print(f"✓ Done in {time.time()-t1:.1f}s | saved -> {output_json}")
    print("📈 MATCHING RESULTS")
    print(f"Exact:   {stats['exact']:4d}/{stats['total']:4d} ({stats['exact_pct']:.1f}%)")
    print(f"Partial: {stats['partial']:4d}/{stats['total']:4d} ({stats['partial_pct']:.1f}%)")
    print(f"None:    {stats['none']:4d}/{stats['total']:4d} ({100.0 - stats['exact_pct'] - stats['partial_pct']:.1f}%)")
    print("🔧 Methods:", dict(method_counts))


if __name__ == "__main__":
    main()