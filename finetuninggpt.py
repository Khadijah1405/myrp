#!/usr/bin/env python3
"""
Medical CCS Dataset Creator (Clean + Token-Aware, Llama-3 Ready)

Features:
- Removes discharge-related sections (prevents label leakage)
- Robust section extraction (bold + abbreviations; correct stop conditions)
- Keeps structure for parsing; lightly flattens at the end
- Safe ID casting
- Optional stratified split (when feasible)
- Token-aware truncation for a target model context (defaults to 8192)
- Option to avoid duplicating clinical text inside QA (default True: avoid)
- UTF-8 JSON outputs + summary stats

Usage:
  python create_ccs_dataset.py \
    --csv textfinal_hcup_categories_FIXEDsmall.csv \
    --outdir ./medical_datasets \
    --base-model unsloth/llama-3-8b-bnb-4bit \
    --max-seq-len 8192 \
    --token-reserve 900 \
    --include-text-in-qa false

Requires:
  pip install pandas scikit-learn transformers
"""

import os
import re
import json
import argparse
from typing import List, Dict, Tuple
from collections import Counter

import pandas as pd
from sklearn.model_selection import train_test_split

# ------------------------------- Cleaning helpers -------------------------------

def remove_discharge_sections(text: str) -> str:
    """Remove discharge-related sections that often contain labels."""
    if not isinstance(text, str) or not text:
        return text

    t = text

    # Use multiline, case-insensitive. Stop at next top-level heading or end.
    patterns = [
        r'(?im)^Discharge Medications?:.*?(?=^\S|\Z)',
        r'(?im)^Discharge Diagnosis(?:es)?:.*?(?=^\S|\Z)',
        r'(?im)^Discharge Instructions?:.*?(?=^\S|\Z)',
        r'(?im)^Follow-?up Instructions?:.*?(?=^\S|\Z)',
        r'(?im)^Discharge Disposition:.*?(?=^\S|\Z)',
        r'(?im)^Discharge Condition:.*?(?=^\S|\Z)',
        r'(?im)^Discharge Summary:.*?(?=^\S|\Z)',
        r'(?im)^Discharge Labs?:.*?(?=^\S|\Z)',
        r'(?im)^Discharge Physical Exam:.*?(?=^\S|\Z)',
        # Optional (often leaks diagnoses)
        r'(?im)^Assessment(?: and)?(?:/)? ?Plan:.*?(?=^\S|\Z)',
        r'(?im)^Assessment\s*/\s*Plan:.*?(?=^\S|\Z)',
        r'(?im)^Plan:.*?(?=^\S|\Z)',
    ]
    for pat in patterns:
        t = re.sub(pat, '', t, flags=re.DOTALL)

    # Normalize whitespace: keep single newlines (for parsing), collapse big gaps/spaces.
    t = re.sub(r'\r\n?', '\n', t)
    t = re.sub(r'\n{3,}', '\n\n', t)    # large gaps → one blank line
    t = re.sub(r'[ \t]{2,}', ' ', t)    # multiple spaces → single space

    return t.strip()

def extract_clinical_sections(clinical_text: str) -> str:
    """Extract CC, HPI, Results, PE, PMH with robust heading detection and correct boundaries."""
    if not isinstance(clinical_text, str) or not clinical_text.strip():
        return ""

    section_char_limits = {
        'Chief Complaint': 800,
        'History of Present Illness': 4000,
        'Pertinent Results': 3000,
        'Physical Exam': 3000,
        'Past Medical History': 2000,
    }

    start_tokens = {
        'Chief Complaint':        [r'Chief Complaint:', r'\*\*Chief Complaint\*\*:', r'CC:'],
        'History of Present Illness': [r'History of Present Illness:', r'\*\*History of Present Illness\*\*:', r'HPI:'],
        'Pertinent Results':      [r'Pertinent Results:', r'\*\*Pertinent Results\*\*:', r'Results:', r'Labs?:'],
        'Physical Exam':          [r'Physical Exam:', r'\*\*Physical Exam\*\*:', r'PE:'],
        'Past Medical History':   [r'Past Medical History:', r'\*\*Past Medical History\*\*:', r'PMH:'],
    }

    # Build stop regex WITHOUT inline flags; we'll pass flags in re.search
    all_headings = []
    for toks in start_tokens.values():
        all_headings.extend(toks)
    all_headings.extend([f"{k}:" for k in section_char_limits.keys()])
    stop_regex = r'^(?:' + '|'.join(all_headings) + r')'   # no (?im) here

    text = clinical_text
    sections_found = {}

    for sec, toks in start_tokens.items():
        for tok in toks:
            # Pass flags= re.IGNORECASE | re.MULTILINE | re.DOTALL
            m = re.search(
                rf'^{tok}\s*(.*?)\s*(?={stop_regex}|\Z)',
                text,
                flags=re.IGNORECASE | re.MULTILINE | re.DOTALL
            )
            if m:
                content = m.group(1).strip()
                content = re.sub(r'\*\*([^*]+)\*\*', r'\1', content)
                if len(content) > 10:
                    sections_found[sec] = content[:section_char_limits[sec]]
                    break

    priority = [
        'Chief Complaint',
        'History of Present Illness',
        'Pertinent Results',
        'Physical Exam',
        'Past Medical History',
    ]

    parts = []
    for sec in priority:
        if sec in sections_found:
            parts.append(f"{sec}: {sections_found[sec]}")

    if parts:
        return " | ".join(parts)

    fallback = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
    return fallback.strip()

def lightly_flatten(s: str) -> str:
    """Flatten excessive whitespace while keeping content readable (use at the end)."""
    if not isinstance(s, str):
        return s
    s = re.sub(r'\r\n?', '\n', s)
    s = re.sub(r'\n{2,}', '\n\n', s)
    s = re.sub(r'[ \t]+', ' ', s)
    return s.strip()


# ------------------------------- QA formatting -------------------------------

SYSTEM_PROMPTS = [
    "You are an experienced physician specializing in internal medicine. Analyze the clinical presentation and provide a precise primary diagnosis using standard medical terminology.",
    "You are a diagnostic expert with extensive clinical experience. Based on the patient data, determine the primary diagnosis using accurate medical terminology.",
    "You are a board-certified internist. Review the clinical information and provide your primary diagnosis using precise medical language.",
    "You are a skilled diagnostician. Analyze the clinical presentation and determine the most likely primary diagnosis using proper medical terminology.",
]

QUESTION_TEMPLATES = [
    "Based on this clinical presentation, what is the primary diagnosis?",
    "What is the most likely diagnosis for this patient?",
    "Given the clinical findings, what diagnosis best explains this case?",
    "What primary diagnosis would you assign based on this clinical data?",
]

def build_chat_prompt(system_msg: str, user_msg: str, answer: str) -> str:
    return (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"{system_msg}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        f"{user_msg}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        f"{answer}<|eot_id|>"
    )

def create_qa_format(
    clinical_text: str,
    target_diagnosis: str,
    prompt_variant: int = 0,
    include_clinical_text_in_qa: bool = False,
) -> str:
    """
    Build the Llama-style chat message with system/user/assistant blocks.

    include_clinical_text_in_qa:
        True  → the clinical text is embedded in the QA prompt (costs tokens)
        False → the QA prompt contains only the question; you feed clinical_text separately in your collator
    """
    sys = SYSTEM_PROMPTS[prompt_variant % len(SYSTEM_PROMPTS)]
    q = QUESTION_TEMPLATES[prompt_variant % len(QUESTION_TEMPLATES)]
    if include_clinical_text_in_qa:
        user_block = f"""{q}

Patient Record:
{clinical_text}"""
    else:
        user_block = q
    return build_chat_prompt(sys, user_block, target_diagnosis)


# ------------------------------- Token utilities -------------------------------

def get_tokenizer(model_name: str):
    """Load a HF tokenizer if available; else return None."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        return tok
    except Exception as e:
        print(f"[WARN] Could not load tokenizer for '{model_name}': {e}")
        return None

def count_tokens(s: str, tok) -> int:
    if tok is None or not isinstance(s, str):
        # Fallback heuristic ~4 chars/token
        return max(1, len(str(s)) // 4)
    return len(tok(s, add_special_tokens=False)["input_ids"])

def trim_to_tokens(text: str, tok, max_tokens: int) -> str:
    """Trim text to max_tokens using tokenizer; fallback to character trim if tokenizer missing."""
    if not isinstance(text, str):
        return text
    if tok is None:
        # Rough fallback (chars ≈ 4 * tokens)
        approx_chars = max_tokens * 4
        return text[:approx_chars]
    ids = tok(text, add_special_tokens=False, truncation=True, max_length=max_tokens)["input_ids"]
    return tok.decode(ids, skip_special_tokens=True)


# ------------------------------- Pipeline -------------------------------

class MedicalDatasetCreator:
    def __init__(
        self,
        csv_path: str,
        base_model: str,
        max_seq_len: int = 8192,
        token_reserve: int = 900,  # budget for system + question + answer
        text_columns: List[str] = None,
        min_text_len: int = 100,
        include_clinical_text_in_qa: bool = False,  # avoid duplication by default
        val_split: float = 0.15,
        output_dir: str = "./medical_datasets",
    ):
        self.csv_path = csv_path
        self.base_model = base_model
        self.max_seq_len = max_seq_len
        self.token_reserve = token_reserve
        self.text_columns = text_columns or [
            'Chief Complaint',
            'History of Present Illness',
            'Past Medical History',
            'Physical Exam',
            'Pertinent Results',
        ]
        self.min_text_len = min_text_len
        self.include_clinical_text_in_qa = include_clinical_text_in_qa
        self.val_split = val_split
        self.output_dir = output_dir
        self.df: pd.DataFrame = None
        self.tok = get_tokenizer(base_model)

    def load_data(self):
        print(f"Loading data from: {self.csv_path}")
        self.df = pd.read_csv(self.csv_path)
        print(f"Loaded {len(self.df)} records")

        # Safe numeric conversion for IDs
        for col in ('subject_id', 'hadm_id'):
            if col in self.df.columns:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce')

    def _row_to_clinical_text(self, row: pd.Series) -> str:
        parts = []
        for field in self.text_columns:
            if field in self.df.columns and pd.notna(row.get(field)):
                content = str(row[field]).strip()
                if content and content.lower() not in ('nan', 'none', 'n/a', 'not available', ''):
                    parts.append(f"**{field}**: {content}")
        if not parts:
            return ""
        raw = "\n\n".join(parts)
        cleaned = remove_discharge_sections(raw)
        extracted = extract_clinical_sections(cleaned)
        flattened = lightly_flatten(extracted)
        return flattened

    def process_records(self) -> List[Dict]:
        print("Processing records...")
        processed: List[Dict] = []
        skipped = {'no_target': 0, 'no_text': 0, 'too_short': 0}

        target_col_candidates = ['hcup_primary_description', 'target', 'primary_ccs_desc']
        target_col = next((c for c in target_col_candidates if c in self.df.columns), None)
        if target_col is None:
            raise ValueError(f"None of the target columns found: {target_col_candidates}")

        # Pre-calc max clinical tokens allowed
        max_clinical_tokens = max(256, self.max_seq_len - self.token_reserve)

        for idx, row in self.df.iterrows():
            target = row.get(target_col, '')
            if pd.isna(target) or not str(target).strip():
                skipped['no_target'] += 1
                continue
            target = str(target).strip()

            clinical_text = self._row_to_clinical_text(row)
            if not clinical_text:
                skipped['no_text'] += 1
                continue
            if len(clinical_text) < self.min_text_len:
                skipped['too_short'] += 1
                continue

            # Token-aware trimming of clinical_text (to fit max_seq_len)
            clinical_text = trim_to_tokens(clinical_text, self.tok, max_clinical_tokens)

            prompt_variant = idx % 4
            qa_text = create_qa_format(
                clinical_text,
                target,
                prompt_variant=prompt_variant,
                include_clinical_text_in_qa=self.include_clinical_text_in_qa,
            )

            rec = {
                'subject_id': int(row['subject_id']) if ('subject_id' in row and pd.notna(row['subject_id'])) else None,
                'hadm_id': int(row['hadm_id']) if ('hadm_id' in row and pd.notna(row['hadm_id'])) else None,
                'clinical_text': clinical_text,
                'target': target,
                'qa_format': qa_text,
                'text_length': len(clinical_text),
                'prompt_variant': prompt_variant,
            }
            processed.append(rec)

            if (idx + 1) % 500 == 0:
                print(f"Processed {idx + 1}/{len(self.df)} records...")

        print("Processing complete:")
        print(f"  Valid records: {len(processed)}")
        print(f"  Skipped - no target: {skipped['no_target']}")
        print(f"  Skipped - no text: {skipped['no_text']}")
        print(f"  Skipped - too short: {skipped['too_short']}")
        return processed

    def create_train_val_split(self, data: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        print(f"Creating train/validation split ({self.val_split:.1%} validation)...")
        y = [d['target'] for d in data]
        cnt = Counter(y)
        can_stratify = all(c >= 2 for c in cnt.values())
        train_data, val_data = train_test_split(
            data,
            test_size=self.val_split,
            random_state=42,
            shuffle=True,
            stratify=y if can_stratify else None
        )
        print(f"Split complete: train={len(train_data)} val={len(val_data)}")
        # Show top-10 label counts in train
        top10 = pd.Series([d['target'] for d in train_data]).value_counts().head(10)
        print("\nTop 10 targets (train):")
        for k, v in top10.items():
            print(f"  {k}: {v}")
        return train_data, val_data

    def save(self, train_data: List[Dict], val_data: List[Dict]) -> Tuple[str, str, str]:
        import os, json
        os.makedirs(self.output_dir, exist_ok=True)

        # -------- Train/Val (SFT-style: WITH answers) --------
        train_path = os.path.join(self.output_dir, "train_dataset.json")
        val_path   = os.path.join(self.output_dir, "val_dataset.json")

        with open(train_path, "w", encoding="utf-8") as f:
            json.dump(train_data, f, indent=2, ensure_ascii=False)
        with open(val_path, "w", encoding="utf-8") as f:
            json.dump(val_data, f, indent=2, ensure_ascii=False)

        # -------- Eval (inference-style: NO answers) --------
        # Keep system+user turns and the assistant header, but REMOVE the gold text.
        eval_records = []
        for d in val_data:
            qa = d.get("qa_format", "")
            # Split once at the assistant header; keep header, drop answer.
            hdr = "<|start_header_id|>assistant"
            if hdr in qa:
                qa_prompt = qa.split(hdr, 1)[0] + hdr + "<|end_header_id|>\n\n"
            else:
                # Fallback: if formatting is unexpected, just provide system+user as-is.
                qa_prompt = qa

            eval_records.append({
                "subject_id": d.get("subject_id"),
                "hadm_id": d.get("hadm_id"),
                "clinical_text": d.get("clinical_text"),
                # keep target for offline scoring, but DO NOT include it in qa_prompt
                "target": d.get("target"),
                "qa_prompt": qa_prompt,   # what you feed to the model at inference
            })

        eval_path = os.path.join(self.output_dir, "eval_dataset.json")
        with open(eval_path, "w", encoding="utf-8") as f:
            json.dump(eval_records, f, indent=2, ensure_ascii=False)

        # -------- Summary (unchanged + a bit of diagnostics) --------
        all_data = train_data + val_data
        summary = {
            "total_records": len(all_data),
            "train_records": len(train_data),
            "val_records": len(val_data),
            "unique_targets": len(set(d['target'] for d in all_data)),
            "avg_text_length": float(sum(d['text_length'] for d in all_data) / max(1, len(all_data))),
            "target_distribution_top20": pd.Series([d['target'] for d in train_data]).value_counts().head(20).to_dict(),
            # Helpful diagnostics on QA token sizes (sampled)
            "qa_token_stats": self._qa_token_stats_sample(train_data),
        }
        summary_path = os.path.join(self.output_dir, "dataset_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print("\nDatasets saved:")
        print(f"  Training (SFT):          {train_path}")
        print(f"  Validation (SFT):        {val_path}")
        print(f"  Eval (inference-style):  {eval_path}")
        print(f"  Summary:                 {summary_path}")

        return train_path, val_path, summary_path
    
    def _qa_token_stats_sample(self, data: List[Dict], sample_n: int = 1000) -> Dict:
        """Rough token stats for QA prompts (debug)."""
        if not data:
            return {}
        subset = data[: min(sample_n, len(data))]
        lens = [count_tokens(d["qa_format"], self.tok) for d in subset]
        return {
            "sampled": len(lens),
            "avg_tokens": round(sum(lens) / len(lens), 1),
            "pct_over_2k": round(100 * sum(l > 2048 for l in lens) / len(lens), 2),
            "pct_over_8k": round(100 * sum(l > 8192 for l in lens) / len(lens), 4),
            "max_tokens": max(lens) if lens else 0,
        }

    def run(self) -> bool:
        print("MEDICAL CCS DATASET CREATION PIPELINE")
        print("=" * 50)
        if not os.path.exists(self.csv_path):
            print(f"Error: Input file '{self.csv_path}' not found.")
            return False

        self.load_data()
        data = self.process_records()
        if not data:
            print("No valid records after processing.")
            return False

        train, val = self.create_train_val_split(data)
        self.save(train, val)
        print(f"\nDataset ready! Train={len(train)} Val={len(val)}")
        return True


# ------------------------------- Main -------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Create CCS training/validation datasets (token-aware).")
    p.add_argument("--csv", required=True, help="Input CSV path")
    p.add_argument("--outdir", default="./medical_datasets", help="Output directory")
    p.add_argument("--base-model", default="unsloth/llama-3-8b-bnb-4bit", help="Tokenizer source model")
    p.add_argument("--max-seq-len", type=int, default=8192, help="Model context window (tokens)")
    p.add_argument("--token-reserve", type=int, default=900, help="Reserve tokens for system+question+answer")
    p.add_argument("--include-text-in-qa", type=str, default="false", choices=["true","false"],
                   help="Embed clinical_text into QA prompt (costs tokens). Default false.")
    p.add_argument("--val-split", type=float, default=0.15, help="Validation split fraction")
    p.add_argument("--min-text-len", type=int, default=100, help="Minimum characters to keep a sample")
    return p.parse_args()

# ------------------------------- Main -------------------------------

def main():
    # HARD-CODED CONFIG
    csv_file = "textfinal_hcup_categories_FIXEDsmall.csv"
    output_dir = "./medical_datasets"
    base_model = "unsloth/llama-3-8b-bnb-4bit"
    max_seq_len = 8192          # LLaMA-3 8B native context
    token_reserve = 900         # leave room for sys + question + answer
    include_clinical_text_in_qa = False  # avoid duplication/tokens
    val_split = 0.15            # 15% validation
    min_text_len = 100          # drop very tiny notes

    print("SIMPLE MEDICAL CCS DATASET CREATOR (Token-Aware)")
    print(f"Input CSV:                 {csv_file}")
    print(f"Output directory:          {output_dir}")
    print(f"Base model (tokenizer):    {base_model}")
    print(f"Max sequence length:       {max_seq_len}")
    print(f"Token reserve (sys+Q+A):   {token_reserve}")
    print(f"QA includes clinical text: {include_clinical_text_in_qa}")
    print(f"Validation split:          {val_split:.1%}")
    print(f"Min text length (chars):   {min_text_len}")

    creator = MedicalDatasetCreator(
        csv_path=csv_file,
        base_model=base_model,
        max_seq_len=max_seq_len,
        token_reserve=token_reserve,
        include_clinical_text_in_qa=include_clinical_text_in_qa,
        val_split=val_split,
        output_dir=output_dir,
        min_text_len=min_text_len,
    )
    ok = creator.run()
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()