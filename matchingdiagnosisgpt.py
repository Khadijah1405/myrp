#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ====== CONFIG ======
cleaned_diagnoses_csv = "discharge_small_clean1.csv"
categories_csv = "final_hcup_mappings.csv"   # your categories file
categories_col_candidates = [
    "category description", "category_description",
    "Category Description", "Category_Description"
]
top_k = 1           # only best match to store in the cleaned file
min_df = 1
ngram_range = (3, 5)
# ====================

# --- normalization same as in prep script ---
ABBREV = {
    r"\bgerd\b": "gastroesophageal reflux disease",
    r"\bnstemi\b": "non st elevation myocardial infarction",
    r"\bstemi\b": "st elevation myocardial infarction",
    r"\baki\b": "acute kidney injury",
    r"\bckd\b": "chronic kidney disease",
    r"\bhtn\b": "hypertension",
    r"\bdm\b": "diabetes mellitus",
    r"\bchf\b": "congestive heart failure",
    r"\bcopd\b": "chronic obstructive pulmonary disease",
    r"\bdvt\b": "deep vein thrombosis",
    r"\bcad\b": "coronary artery disease",
    r"\buti\b": "urinary tract infection",
    r"\bhiv\b": "human immunodeficiency virus",
    r"\bhcv\b": "hepatitis c virus",
}

def _norm_for_match(s: str) -> str:
    if not isinstance(s, str) or not s.strip():
        return ""
    s = s.lower()
    s = re.sub(r"[—–]", "-", s)
    s = re.sub(r"\s+", " ", s).strip()
    for pat, repl in ABBREV.items():
        s = re.sub(pat, repl, s, flags=re.I)
    s = re.sub(r"\bstatus post\b|\bhistory of\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" ,.;:-")
    return s

def pick_column(df: pd.DataFrame, candidates) -> str:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise SystemExit(f"None of the expected columns found in categories file. Available: {list(df.columns)}")

def main():
    # Load data
    diag = pd.read_csv(cleaned_diagnoses_csv, dtype=str)
    cats = pd.read_csv(categories_csv, dtype=str)

    cat_col = pick_column(cats, categories_col_candidates)

    # Ensure normalized concat exists
    if "Diagnoses_norm_concat" not in diag.columns:
        def _fallback_norm(s: str) -> str:
            s = (s or "").lower()
            s = re.sub(r"\s+", " ", s).strip()
            return s
        primn = diag.get("Primary_Diagnosis_norm", diag.get("Primary_Diagnosis", "")).fillna("").apply(_fallback_norm)
        secn  = diag.get("Secondary_Diagnosis_norm", diag.get("Secondary_Diagnosis", "")).fillna("").apply(_fallback_norm)
        diag["Diagnoses_norm_concat"] = (primn + " " + secn).str.strip()

    # Normalize categories same way as diagnoses
    cats["category_original"] = cats[cat_col]
    cats["category_norm"] = cats[cat_col].fillna("").apply(_norm_for_match)

    # Build corpora
    diag_corpus = diag["Diagnoses_norm_concat"].fillna("")
    cat_corpus  = cats["category_norm"].fillna("")

    # Vectorize
    vec = TfidfVectorizer(analyzer="char", ngram_range=ngram_range, min_df=min_df)
    X_diag = vec.fit_transform(diag_corpus)
    Y_cat  = vec.transform(cat_corpus)

    # Cosine similarity (diagnosis → category)
    S = cosine_similarity(X_diag, Y_cat)  # shape: [num_diag x num_cat]

    # Best match per diagnosis row
    best_idx = S.argmax(axis=1)
    best_score = S.max(axis=1)

    diag["matched_category_description"] = cats.loc[best_idx, "category_original"].values
    diag["matched_category_norm"] = cats.loc[best_idx, "category_norm"].values
    diag["matched_score"] = best_score

    # Save back to same file (or change path if you want a new one)
    diag.to_csv(cleaned_diagnoses_csv, index=False)
    print(f"✅ Matching columns added to: {cleaned_diagnoses_csv}")
    print(diag[["Primary_Diagnosis", "Secondary_Diagnosis", "matched_category_description", "matched_score"]].head(10))

if __name__ == "__main__":
    main()