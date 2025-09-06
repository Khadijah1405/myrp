#!/usr/bin/env python3
"""
BERT-Embedding Retrieval + Index-Only LLM Selection for CCS Diagnosis Inference

- Train-side retrieval uses Sentence-BERT embeddings (no TF-IDF).
- Candidate set = most frequent labels among nearest train cases (cosine).
- LLM chooses by INDEX ONLY from numbered OPTIONS (prevents label copying).
- Canonical normalization + fuzzy snapping kept.
- Downweights generic/symptom/encounter labels in neighbor aggregation.

Inputs:
  - test_qa_format_clean.jsonl
  - train_qa_format_clean.jsonl

Outputs:
  - diagnosis_predictions_bert.json (results + debug)
"""

import os, re, gc, json, time, difflib
from datetime import datetime
from typing import List, Dict, Set, Optional
from collections import defaultdict, Counter

import numpy as np
import torch

# ---------------- Unsloth LLM ----------------
try:
    from unsloth import FastLanguageModel
    UNSLOTH_OK = True
except Exception as e:
    print("❌ Unsloth not installed or failed to import:", e)
    UNSLOTH_OK = False

# ------------- Embedding + Index ------------
try:
    from sentence_transformers import SentenceTransformer
    SBERT_OK = True
except Exception as e:
    print("❌ sentence-transformers not installed:", e)
    SBERT_OK = False

try:
    import faiss                   # optional, for speed
    FAISS_OK = True
except Exception:
    FAISS_OK = False

from sklearn.neighbors import NearestNeighbors  # fallback if no FAISS

# ----------------- Config -------------------
INFERENCE_INSTRUCTION = (
    "You are a physician. From admission-time clinical data, identify the single most likely "
    "primary discharge diagnosis category (CCS/CCSR broad category). "
    "Return ONLY the diagnosis category name. Do not add extra words or formatting."
)

EMBEDDING_MODEL_CANDIDATES = [
    "BAAI/bge-small-en-v1.5",        # strong & small
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-MiniLM-L12-v2",
]

# Labels that tend to be generic/encounter/symptom-like -> downweight
GENERIC_LABEL_SUBSTRINGS = [
    "signs and symptoms",
    "encounter for observation",
    "screening and history of",
    "other specified",
    "unspecified",
    "aftercare",
    "status",
    "subsequent encounter",
]

# ---------------- Normalization -------------
def _normalize_spaces(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())

def canonicalize_label_text(s: str) -> str:
    if not s: return ""
    x = _normalize_spaces(s).lower()
    synonyms = {
        "sepsis": "septicemia (except in labor)",
        "heart attack": "acute myocardial infarction",
        "stroke": "cerebrovascular disease",
        "copd": "chronic obstructive pulmonary disease and bronchiectasis",
        "uti": "urinary tract infection",
    }
    return synonyms.get(x, x)

def load_canonical_label_set_from_jsonl(path: str) -> Set[str]:
    labels = set()
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    tgt = canonicalize_label_text(obj.get("target_diagnosis", ""))
                    if tgt: labels.add(tgt)
                except Exception:
                    pass
    return labels

# ------------- Train corpus & summaries -----
def extract_summary_for_vectorizer(user_text: str) -> str:
    """Cheap, deterministic summary for embedding."""
    t = (user_text or "")
    t = re.sub(r"\*\*|\*", " ", t)               # strip markdown
    t = re.sub(r"[^A-Za-z0-9 \n:]", " ", t)      # keep alnum
    t = re.sub(r"\s+", " ", t).strip()
    return t[:1200]

def build_train_corpus(train_jsonl: str):
    X_text, y_labels = [], []
    with open(train_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            user = next((m.get("content","") for m in obj.get("messages", []) if m.get("role")=="user"), "")
            summary = extract_summary_for_vectorizer(user)
            label = canonicalize_label_text(obj.get("target_diagnosis",""))
            if summary and label:
                X_text.append(summary)
                y_labels.append(label)
    return X_text, y_labels

# ------------- Embedding index utils --------
class EmbeddingIndex:
    def __init__(self, model_name_list=EMBEDDING_MODEL_CANDIDATES, use_faiss=True, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.dim = None
        self.use_faiss = use_faiss and FAISS_OK
        self.faiss_index = None
        self.nn = None
        self.train_matrix = None

        if not SBERT_OK:
            raise RuntimeError("sentence-transformers is required.")

        # Load first available model
        last_err = None
        for name in model_name_list:
            try:
                print(f"Loading embedding model: {name}")
                self.model = SentenceTransformer(name, device=self.device)
                self.dim = self.model.get_sentence_embedding_dimension()
                print(f"✓ Loaded embedder '{name}' (dim={self.dim})")
                break
            except Exception as e:
                print(f"  Failed '{name}': {e}")
                last_err = e
        if self.model is None:
            raise RuntimeError(f"Failed to load any embedding model: {last_err}")

    def encode(self, texts: List[str], batch_size=256, normalize=True) -> np.ndarray:
        emb = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=normalize, show_progress_bar=False)
        return np.asarray(emb, dtype=np.float32)

    def fit(self, train_embeddings: np.ndarray):
        if self.use_faiss:
            index = faiss.IndexFlatIP(train_embeddings.shape[1])  # cosine if vectors normalized
            index.add(train_embeddings)
            self.faiss_index = index
            self.train_matrix = train_embeddings
            print(f"FAISS index built with {train_embeddings.shape[0]} vectors.")
        else:
            self.nn = NearestNeighbors(n_neighbors=80, metric="cosine", algorithm="brute")
            self.nn.fit(train_embeddings)
            self.train_matrix = train_embeddings
            print(f"sklearn NearestNeighbors index built with {train_embeddings.shape[0]} vectors.")

    def kneighbors(self, query_emb: np.ndarray, n_neighbors: int = 80):
        if self.use_faiss and self.faiss_index is not None:
            # FAISS expects (n, dim)
            D, I = self.faiss_index.search(query_emb, n_neighbors)
            # FAISS returns inner-product distances (similarities). convert to pseudo "distance"
            # Here embeddings are normalized => dot = cosine similarity.
            distances = 1.0 - D
            return distances, I
        elif self.nn is not None:
            distances, indices = self.nn.kneighbors(query_emb, n_neighbors=n_neighbors, return_distance=True)
            return distances, indices
        else:
            raise RuntimeError("Index is not built.")

# ----------------- LLM wrapper --------------
class LLMWrapper:
    def __init__(self, debug=True):
        self.debug = debug
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.tok = None

    def load(self):
        if not UNSLOTH_OK:
            raise RuntimeError("Unsloth is required for LLM prompting.")
        print("🤖 Loading Unsloth model...")
        self.model, self.tok = FastLanguageModel.from_pretrained(
            model_name="unsloth/llama-3-8b-bnb-4bit",
            max_seq_length=4096,
            dtype=None,
            load_in_4bit=True,
            device_map="auto",
        )
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        FastLanguageModel.for_inference(self.model)
        self.model.eval()
        torch.set_grad_enabled(False)
        print("✓ Unsloth model ready")

    def choose_index(self, case_text: str, options: List[str]) -> Optional[int]:
        if not options:
            return None
        numbered = "\n".join(f"{i+1}. {o}" for i, o in enumerate(options))
        prompt = (
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n"
            "You are a physician. Choose the single best diagnosis category from OPTIONS for the clinical case. "
            "Reply with the INDEX NUMBER only (e.g., '7'). Do NOT write words.\n"
            "<|eot_id|><|start_header_id|>user<|end_header_id|>\n"
            f"CLINICAL CASE:\n{case_text}\n\nOPTIONS:\n{numbered}\n\n"
            "Answer with the index number only:\n"
            "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n"
        )
        inputs = self.tok(prompt, return_tensors="pt", truncation=True, max_length=2048)
        if self.device == "cuda":
            inputs = inputs.to("cuda")
        with torch.no_grad():
            out = self.model.generate(
                input_ids=inputs.input_ids,
                max_new_tokens=6,
                temperature=0.0, do_sample=False, top_p=1.0,
                pad_token_id=self.tok.eos_token_id,
                repetition_penalty=1.02,
            )
        gen = out[0][inputs.input_ids.shape[1]:]
        raw = self.tok.decode(gen, skip_special_tokens=True).strip()
        raw = raw.split()[0] if raw else ""
        m = re.match(r"^\D*?(\d{1,3})", raw)
        if not m:
            return None
        idx = int(m.group(1))
        if 1 <= idx <= len(options):
            return idx - 1
        return None

# -------------- Main inference class --------
class BertKNNMedicalInference:
    def __init__(self, debug: bool = True):
        self.debug = debug
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.canonical_labels: Set[str] = set()

        # Build LLM
        self.llm = LLMWrapper(debug=debug)
        # Build embed index
        self.index = EmbeddingIndex(use_faiss=True, device=self.device)

        # Train memory
        self.train_texts = None
        self.train_labels = None
        self.train_embs = None

    # ---------- clinical summary (reuseable) ----------
    def extract_clinical_summary(self, user_text: str) -> str:
        if not user_text:
            return ""
        txt = user_text.strip()
        txt = re.sub(r'\*\*([^*]+)\*\*', r'\1', txt)
        txt = re.sub(r'\*([^*]+)\*', r'\1', txt)
        lines = [l.strip() for l in txt.splitlines() if l.strip()]
        keep = []
        clinical_indicators = [
            "chief complaint", "history of present illness", "hpi", "physical exam",
            "examination", "pertinent results", "labs", "laboratory", "imaging",
            "medications", "allergies", "symptoms", "patient", "admits", "presents"
        ]
        for line in lines:
            L = line.lower()
            if any(skip in L for skip in ["discharge", "follow-up", "instructions", "disposition", "plan:", "assessment"]):
                continue
            if any(ind in L for ind in clinical_indicators):
                clean = re.sub(r'^[*#\-\s]*', '', line)
                clean = re.sub(r':+$', '', clean)
                if len(clean) > 5:
                    keep.append(clean)
        if not keep:
            for line in lines[:10]:
                if len(line) > 10 and not line.startswith(('===','---','***')):
                    keep.append(line)
        summary = "\n".join(keep[:6])
        summary = summary[:1000]
        summary = re.sub(r'\n\s*\n', '\n', summary)
        if self.debug and summary:
            print(f"  Clinical summary: {summary[:150]}...")
        return summary

    # ---------- candidate construction via embeddings ----------
    def build_index(self, train_jsonl: str):
        print("Building train corpus and embedding index...")
        X_text, y_labels = build_train_corpus(train_jsonl)
        self.train_texts, self.train_labels = X_text, y_labels
        self.train_embs = self.index.encode(X_text, batch_size=256, normalize=True)
        self.index.fit(self.train_embs)
        print(f"✓ Train cases: {len(self.train_texts)} | labels: {len(self.train_labels)}")

    def neighbor_candidates(self, summary: str, topk_neighbors: int = 80, topk_labels: int = 40) -> List[str]:
        if not summary:
            return []
        q = self.index.encode([summary], batch_size=1, normalize=True)
        distances, indices = self.index.kneighbors(q, n_neighbors=topk_neighbors)
        idxs = indices[0]
        dists = distances[0]

        # Weighted label tally (downweight generic labels)
        counts = defaultdict(float)
        for r, idx in enumerate(idxs):
            lab = self.train_labels[idx]
            d = dists[r]
            w = 1.0 / (1.0 + d)  # higher weight for closer neighbor
            # generic downweight
            lw = lab.lower()
            if any(s in lw for s in GENERIC_LABEL_SUBSTRINGS):
                w *= 0.6
            counts[lab] += w

        ranked = sorted(counts.items(), key=lambda z: z[1], reverse=True)
        return [lab for lab, _ in ranked[:topk_labels]]

    # -------------- normalization & snapping ------------
    def snap_to_canonical(self, label: str) -> str:
        if not label: return ""
        lab = canonicalize_label_text(label)
        if lab in self.canonical_labels:
            return lab
        if self.canonical_labels:
            match = difflib.get_close_matches(lab, list(self.canonical_labels), n=1, cutoff=0.85)
            if match:
                return match[0]
        return lab

    # ------------------- prediction ---------------------
    def predict_one(self, messages: List[Dict[str, str]], i: int = 0) -> tuple[str, Dict]:
        if self.debug: print(f"\n🔍 Sample {i}")
        user_text = next((m.get("content","") for m in messages if m.get("role")=="user"), "")
        summary = self.extract_clinical_summary(user_text)
        if not summary:
            return "", {"method":"none","text_length":0}

        cands = self.neighbor_candidates(summary, topk_neighbors=80, topk_labels=40)
        if self.debug: print(f"  Candidates ({len(cands)}): {cands[:6]}{' ...' if len(cands)>6 else ''}")

        pick_idx = self.llm.choose_index(summary, cands)
        if pick_idx is not None:
            final_pred = cands[pick_idx]
            method = "llm_knn_index"
        else:
            # Fallback to top neighbor label
            final_pred = cands[0] if cands else ""
            method = "fallback_topcand"

        if self.debug: print(f"  Final: {final_pred} ({method})")
        return final_pred, {"method": method, "text_length": len(summary)}

    # ------------------- run & eval ---------------------
    def run(self, test_jsonl: str, train_jsonl: str, out_json: str, max_samples: Optional[int] = 50):
        # Load LLM
        self.llm.load()
        # Canonical set
        self.canonical_labels = load_canonical_label_set_from_jsonl(train_jsonl)
        # Build embedding index
        self.build_index(train_jsonl)

        with open(test_jsonl, "r", encoding="utf-8") as f:
            items = [json.loads(line) for line in f]
        if max_samples:
            items = items[:max_samples]
            print(f"Limiting to {max_samples} samples.")

        results = []
        t0 = time.time()
        for i, ex in enumerate(items):
            try:
                pred_raw, dbg = self.predict_one(ex["messages"], i)
                tgt_raw = ex.get("target_diagnosis","")

                # ensure non-empty prediction
                if not pred_raw:
                    # build quick fallback
                    user = next((m.get("content","") for m in ex.get("messages", []) if m.get("role")=="user"), "")
                    summ = extract_summary_for_vectorizer(user)
                    cands = self.neighbor_candidates(summ, topk_neighbors=80, topk_labels=40)
                    pred_raw = cands[0] if cands else ""

                pred_norm = self.snap_to_canonical(pred_raw)
                tgt_norm = self.snap_to_canonical(tgt_raw)

                results.append({
                    "idx": i,
                    "subject_id": ex.get("subject_id"),
                    "hadm_id": ex.get("hadm_id"),
                    "predicted_raw": pred_raw,
                    "predicted_norm": pred_norm,
                    "target_raw": tgt_raw,
                    "target_norm": tgt_norm,
                    "debug_info": dbg,
                    "timestamp": datetime.now().isoformat(),
                })

                if (i+1) % 10 == 0 or i < 10:
                    print(f"[{i+1:3d}/{len(items):3d}] {pred_norm or '(empty)'}")

                if (i+1) % 5 == 0:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            except Exception as e:
                print(f"❌ Error on sample {i}: {e}")
                results.append({
                    "idx": i,
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                })

        with open(out_json, "w", encoding="utf-8") as f:
            json.dump({"results": results}, f, ensure_ascii=False, indent=2)

        print(f"✓ Done in {time.time()-t0:.1f}s | saved -> {out_json}")
        return results

    def evaluate(self, out_json: str):
        with open(out_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        results = data.get("results", [])

        valid = [r for r in results if "predicted_norm" in r]
        if not valid:
            print("No valid results to evaluate.")
            return

        exact=partial=none=0
        for r in valid:
            pred = r.get("predicted_norm","")
            tgt  = r.get("target_norm","")
            if pred and tgt and pred == tgt:
                exact += 1
            elif pred and tgt and self._sim(pred, tgt) > 0.7:
                partial += 1
            else:
                none += 1
        total = len(valid)
        print("\n📈 MATCHING RESULTS")
        print(f"Exact:   {exact}/{total} ({100*exact/total:.1f}%)")
        print(f"Partial: {partial}/{total} ({100*partial/total:.1f}%)")
        print(f"None:    {none}/{total} ({100*none/total:.1f}%)")

    @staticmethod
    def _sim(a: str, b: str) -> float:
        A = set(a.split()); B = set(b.split())
        if not A or not B: return 0.0
        return len(A & B)/len(A | B)

# --------------------- main -----------------
def main():
    test_jsonl  = os.environ.get("INFER_INPUT", "test_qa_format_clean.jsonl")
    train_jsonl = os.environ.get("INFER_TRAIN", "1000test_qa_format.jsonl")
    out_json    = os.environ.get("INFER_OUTPUT", "diagnosis_predictions_bert.json")
    max_samples = int(os.environ.get("INFER_MAX_SAMPLES", "1000"))

    print("🏥 BERT-EMBED RETRIEVAL INFERENCE")
    print(f"Test:  {test_jsonl}")
    print(f"Train: {train_jsonl}")
    print(f"Out:   {out_json}")
    print(f"Max:   {max_samples}")
    print(f"CUDA:  {'yes' if torch.cuda.is_available() else 'no'}")
    if not os.path.exists(test_jsonl):
        print(f"❌ Missing {test_jsonl}")
        return
    if not os.path.exists(train_jsonl):
        print(f"❌ Missing {train_jsonl}")
        return

    engine = BertKNNMedicalInference(debug=True)
    res = engine.run(test_jsonl, train_jsonl, out_json, max_samples=max_samples)
    if res:
        engine.evaluate(out_json)

if __name__ == "__main__":
    main()