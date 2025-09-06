#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
import pandas as pd

# ====== CONFIG ======
input_file = "discharge_small.csv"          # input CSV file
output_file = "discharge_small_clean1.csv"  # output CSV file
source_col = "Discharge Diagnosis"          # column to parse
encoding = "utf-8-sig"
separator = ","
# ====================

# --- Label patterns ---
PRIMARY_PAT = re.compile(
    r'(?:(?<=^)\s*\bprimary(?:\s+(?:dx|diagnosis|diagnoses))?\b|\bprimary(?:\s+(?:dx|diagnosis|diagnoses))?\s*[:\-])',
    re.I
)
SECONDARY_PAT = re.compile(
    r'\bsecondary(?:\s+(?:dx|diagnosis|diagnoses))?\b\s*[:\-]?',
    re.I
)

def _normalize_text_for_labels(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.replace("–", "-").replace("—", "-")
    return s.strip()

def _protect_commas(s: str) -> str:
    s = re.sub(r',\s*(nos)\b', r'<<COMMA>> \1', s, flags=re.I)
    s = re.sub(r',\s*(stage(?:\s+[ivx0-9]+)?)\b', r'<<COMMA>> \1', s, flags=re.I)
    return s

def _unprotect_commas(s: str) -> str:
    return s.replace("<<COMMA>>", ",")

def _clean_bullets_and_separators(s: str) -> str:
    if not s:
        return ""
    s = re.sub(r'(^|[ ,;])-\s*', r'\1', s)
    s = re.sub(r'\s+', ' ', s)
    s = _protect_commas(s)
    sep = re.compile(r'\s*(?:,|;|\||/|\band\b)\s+', re.I)
    parts = [p.strip(" -;,:/") for p in sep.split(s) if p.strip(" -;,:/")]
    out = []
    seen = set()
    for p in parts:
        p = _unprotect_commas(p)
        p = re.sub(r'\s+', ' ', p).strip(' .;:,/-')
        if not p:
            continue
        key = p.lower()
        if key in seen:
            continue
        seen.add(key)
        if p:
            p = p[0].upper() + p[1:]
        out.append(p)
    return ', '.join(out)

def _final_tidy(s: str) -> str:
    s = re.sub(r'^[\s:–—-]+', '', s)
    s = s.replace('\n', ' ')
    s = re.sub(r'\s+', ' ', s)
    s = _clean_bullets_and_separators(s)
    return s.strip(' ,.;:-')

# ---- Normalization for matching ----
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
STOP_PHRASES = [r"\bstatus post\b", r"\bhistory of\b"]

def _norm_for_match(s: str) -> str:
    if not isinstance(s, str) or not s.strip():
        return ""
    s = s.lower()
    s = re.sub(r"[—–]", "-", s)
    s = re.sub(r"\s+", " ", s).strip()
    for pat, repl in ABBREV.items():
        s = re.sub(pat, repl, s, flags=re.I)
    for pat in STOP_PHRASES:
        s = re.sub(pat, " ", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip(" ,.;:-")
    return s

def parse_discharge_dx(raw: str):
    if raw is None or (isinstance(raw, float) and pd.isna(raw)) or not str(raw).strip():
        return "", ""
    txt = _normalize_text_for_labels(str(raw))
    prim = PRIMARY_PAT.search(txt)
    sec  = SECONDARY_PAT.search(txt)

    if sec and not prim:
        following = txt[sec.end(): sec.end() + 24].lower()
        if not re.match(r'\s*(?:dx|diagnosis|diagnoses|[:\-])', following):
            sec = None

    primary_text, secondary_text = "", ""
    if prim and sec:
        if prim.start() < sec.start():
            primary_text = txt[prim.end():sec.start()]
            secondary_text = txt[sec.end():]
        else:
            secondary_text = txt[sec.end():prim.start()]
            primary_text   = txt[prim.end():]
    elif prim and not sec:
        primary_text = txt[prim.end():]
    elif sec and not prim:
        before = txt[:sec.start()].strip()
        secondary_text = txt[sec.end():]
        primary_text = before if before else ""
        if not primary_text and not secondary_text:
            primary_text = txt
    else:
        primary_text = txt

    primary_text   = _final_tidy(primary_text)
    secondary_text = _final_tidy(secondary_text)
    return primary_text, secondary_text

def main():
    df = pd.read_csv(input_file, dtype=str, encoding=encoding, sep=separator)

    if source_col not in df.columns:
        raise SystemExit(f"Column '{source_col}' not found. Available columns: {list(df.columns)}")

    prim_sec = df[source_col].apply(lambda x: pd.Series(parse_discharge_dx(x)))
    prim_sec.columns = ["Primary_Diagnosis", "Secondary_Diagnosis"]

    prim_sec["Primary_Diagnosis_norm"]   = prim_sec["Primary_Diagnosis"].apply(_norm_for_match)
    prim_sec["Secondary_Diagnosis_norm"] = prim_sec["Secondary_Diagnosis"].apply(_norm_for_match)

    out = pd.concat([df, prim_sec], axis=1)
    out = out[["Primary_Diagnosis", "Secondary_Diagnosis", "Primary_Diagnosis_norm", "Secondary_Diagnosis_norm"]]

    out.to_csv(output_file, index=False, encoding=encoding)
    print(f"✅ Cleaned file saved as: {output_file}")

if __name__ == "__main__":
    main()