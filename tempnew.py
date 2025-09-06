#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
import unicodedata
import argparse
from typing import List
import pandas as pd

# --- Abbreviation expansions (extend as needed) ---
ABBREV = {
    r"\bgerd\b": "gastroesophageal reflux disease",
    r"\bnstemi\b": "non-st elevation myocardial infarction",
    r"\bstemi\b": "st elevation myocardial infarction",
    r"\baki\b": "acute kidney injury",
    r"\bckd\b": "chronic kidney disease",
    r"\bckd\s*iv\b": "chronic kidney disease stage 4",
    r"\bckd\s*stage\s*iv\b": "chronic kidney disease stage 4",
    r"\bhtn\b": "hypertension",
    r"\bdm\b": "diabetes mellitus",
    r"\bdm\s*ii\b": "diabetes mellitus type 2",
    r"\bdm\s*i{0,1}i{0,1}\b": "diabetes mellitus type 2",
    r"\bdmii\b": "diabetes mellitus type 2",
    r"\bdm\s*2\b": "diabetes mellitus type 2",
    r"\bmi\b": "myocardial infarction",
    r"\bchf\b": "congestive heart failure",
    r"\bcopd\b": "chronic obstructive pulmonary disease",
    r"\bdvt\b": "deep vein thrombosis",
    r"\bpe\b": "pulmonary embolism",
    r"\bpad\b": "peripheral arterial disease",
    r"\bcad\b": "coronary artery disease",
    r"\buti\b": "urinary tract infection",
    r"\bhcv\b": "hepatitis c virus",
    r"\bhbv\b": "hepatitis b virus",
    r"\bhiv\b": "human immunodeficiency virus",
    r"\bgi\b": "gastrointestinal",
    r"\bnos\b": "unspecified",
}

# --- Phrases to down-weight/remove (tune for your needs) ---
STOP_PHRASES = [
    r"\bstatus post\b", r"\bs/p\b", r"\bhistory of\b", r"\bhx of\b",
    r"\bpost[- ]?op(erative)?\b", r"\bpost[- ]?operative\b", r"\bpost[- ]?surgical\b",
    r"\blikely\b", r"\bprobable\b", r"\bpossible\b", r"\bconcern for\b",
    r"\battributed to\b", r"\bassociated with\b", r"\brequiring\b",
    r"\bdeferred\b", r"\bgaf.*\b", r"\baxis\s*[ivx]+.*\b",
    r"\bii-.*\b", r"\biii-.*\b", r"\biv-.*\b", r"\bv-.*\b",
    r"\bmedication non[- ]adherence\b",
]

# Split on commas/semicolons/slashes/“ - ”/“ and ”
SEP_REGEX = re.compile(r"\s*(?:,|;|/|(?:\s+-\s+)|(?:\s+and\s+))\s*", re.IGNORECASE)

# Single-word keep list (prevents dropping true single-term dx)
KEEP_SINGLE = {
    "ascites","dementia","epistaxis","nausea","vomiting","hematuria","anemia",
    "hypertension","hypothyroidism","hypotension","hyperkalemia","cirrhosis",
    "chronic obstructive pulmonary disease","hiv","gerd","nstemi","uti",
    "bladder cancer","urothelial carcinoma","diverticulitis","diverticulosis",
    "heart failure","congestive heart failure","pulmonary embolism",
    "deep vein thrombosis","coronary artery disease","chronic kidney disease",
    "acute kidney injury"
}

def _normalize_text(s: str) -> str:
    if not isinstance(s, str) or not s.strip():
        return ""
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("—", "-").replace("–", "-")
    s = re.sub(r"\s+", " ", s)
    return s.strip()

def _lower_punct(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[\.]", " ", s)  # strip stray periods
    s = re.sub(r"\s+", " ", s).strip()
    return s

def _expand_abbrev(s: str) -> str:
    for pat, repl in ABBREV.items():
        s = re.sub(pat, repl, s, flags=re.IGNORECASE)
    return s

def _remove_stop_phrases(s: str) -> str:
    for pat in STOP_PHRASES:
        s = re.sub(pat, " ", s, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", s).strip()

def _strip_non_content(s: str) -> str:
    # Remove parenthetical bits like (BIRADS 5), GAF scores, etc.
    s = re.sub(r"\([^)]*\b(birads|score|gaf|axis)[^)]*\)", " ", s, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", s).strip()

def _split_phrases(s: str) -> List[str]:
    # Protect parentheses from accidental splits
    def protect_parens(m):
        inner = m.group(1)
        safe = re.sub(SEP_REGEX, ", ", inner)
        return f"({safe})"
    s = re.sub(r"\(([^)]*)\)", protect_parens, s)
    parts = SEP_REGEX.split(s)
    out = []
    for p in parts:
        p = p.strip(" -;,:/")
        if p:
            out.append(p)
    return out

def _cleanup_piece(p: str) -> str:
    p = p.strip()
    p = re.sub(r"\s+", " ", p)
    p = re.sub(r"^[^a-z0-9]+", "", p)
    if len(p) <= 2 and p not in KEEP_SINGLE:
        return ""
    return p

def normalize_diagnosis_cell(cell: str) -> list:
    s = _normalize_text(cell)
    s = _lower_punct(s)
    s = _expand_abbrev(s)
    s = _remove_stop_phrases(s)
    s = _strip_non_content(s)
    if not s:
        return []
    pieces = _split_phrases(s)
    cleaned = []
    for p in pieces:
        p = _cleanup_piece(p)
        if p:
            cleaned.append(p)
    # de-duplicate preserving order
    seen = set()
    uniq = []
    for x in cleaned:
        key = re.sub(r"\s+", " ", x.lower()).strip()
        if key and key not in seen:
            seen.add(key)
            uniq.append(x)
    return uniq

def clean_dataframe(df: pd.DataFrame,
                    primary_col: str = "Primary_Diagnosis",
                    secondary_col: str = "Secondary_Diagnosis") -> pd.DataFrame:
    if primary_col not in df.columns or secondary_col not in df.columns:
        raise ValueError(f"Input file must contain '{primary_col}' and '{secondary_col}' columns.")

    out = df.copy()
    out["primary_clean_list"] = out[primary_col].fillna("").map(normalize_diagnosis_cell)
    out["secondary_clean_list"] = out[secondary_col].fillna("").map(normalize_diagnosis_cell)

    merged = []
    for p, s in zip(out["primary_clean_list"], out["secondary_clean_list"]):
        seen = set()
        row = []
        for lst in (p, s):
            for x in lst:
                key = re.sub(r"\s+", " ", x.lower()).strip()
                if key not in seen:
                    seen.add(key)
                    row.append(x)
        merged.append(row)
    out["diagnoses_merged_list"] = merged
    out["diagnoses_merged_str"] = out["diagnoses_merged_list"].map(lambda xs: "; ".join(xs))

    return out

def main():
    ap = argparse.ArgumentParser(description="Clean Primary/Secondary diagnosis columns.")
    ap.add_argument("--infile", required=True, help="Input CSV/TSV file with Primary_Diagnosis and Secondary_Diagnosis")
    ap.add_argument("--outfile", required=True, help="Output CSV path")
    ap.add_argument("--sep", default=None, help="Delimiter override (default auto: ',' for .csv, '\\t' for .tsv/.txt)")
    ap.add_argument("--primary-col", default="Primary_Diagnosis", help="Primary diagnosis column name")
    ap.add_argument("--secondary-col", default="Secondary_Diagnosis", help="Secondary diagnosis column name")
    args = ap.parse_args()

    sep = args.sep
    if sep is None:
        if args.infile.lower().endswith((".tsv", ".txt")):
            sep = "\t"
        else:
            sep = ","

    df = pd.read_csv(args.infile, sep=sep, dtype=str, keep_default_na=False)
    cleaned = clean_dataframe(df, primary_col=args.primary_col, secondary_col=args.secondary_col)
    cleaned.to_csv(args.outfile, index=False)
    print(f"Wrote: {args.outfile}")

if __name__ == "__main__":
    main()