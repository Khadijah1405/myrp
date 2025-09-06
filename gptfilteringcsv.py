#!/usr/bin/env python3
import re
import pandas as pd

# ====== CONFIG ======
input_file = "discharge_small.csv"  # input CSV file
output_file = "discharge_small_clean.csv"  # output CSV file
source_col = "Discharge Diagnosis"  # column to clean
encoding = "utf-8-sig"
separator = ","
# ====================

# Label patterns - match only at start or with :/-
PRIMARY_PAT = re.compile(
    r'(?:(?<=^)\s*\bprimary(?:\s+(?:dx|diagnosis|diagnoses))?\b|\bprimary(?:\s+(?:dx|diagnosis|diagnoses))?\s*[:\-])',
    re.I
)
SECONDARY_PAT = re.compile(
    r'\bsecondary(?:\s+(?:dx|diagnosis|diagnoses))?\b\s*[:\-]?',
    re.I
)

def _normalize_text_for_labels(s: str) -> str:
    s = s.replace('–', '-').replace('—', '-')
    return s.strip()

def _clean_bullets_and_separators(s: str) -> str:
    if not s:
        return ""
    s = re.sub(r'(^|[ ,;])-\s*', r'\1', s)
    s = s.replace(';', ',')
    s = re.sub(r'\s*\|\s*', ', ', s)
    s = re.sub(r'\s*/\s*', ', ', s)
    s = re.sub(r'\s*,\s*', ', ', s)
    s = re.sub(r',\s*,+', ', ', s)
    s = re.sub(r'\s+', ' ', s).strip(' ,.;-')

    parts = [p.strip(' .-') for p in s.split(',') if p.strip(' .-')]
    seen, out = set(), []
    for p in parts:
        key = p.lower()
        if key not in seen:
            seen.add(key)
            # Capitalize first letter, leave rest as original
            out.append(p[0].upper() + p[1:] if p else p)
    return ', '.join(out)

def _final_tidy(s: str) -> str:
    # Remove leading colons/dashes/spaces after label removal
    s = re.sub(r'^[\s:–—-]+', '', s)
    s = s.replace('\n', ' ')
    s = re.sub(r'\s+', ' ', s)
    s = _clean_bullets_and_separators(s)
    return s.strip(' ,.;:-')

def parse_discharge_dx(raw: str):
    if pd.isna(raw) or not str(raw).strip():
        return "", ""

    txt = _normalize_text_for_labels(str(raw))

    prim = PRIMARY_PAT.search(txt)
    sec  = SECONDARY_PAT.search(txt)

    # --- Guard: avoid false 'secondary' like "secondary tumor" when no Primary heading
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
    # Load CSV
    df = pd.read_csv(input_file, dtype=str, encoding=encoding, sep=separator)
    if source_col not in df.columns:
        raise SystemExit(
            f"Column '{source_col}' not found. Available columns:\n{list(df.columns)}"
        )

    # Apply parser
    prim_sec = df[source_col].apply(lambda x: pd.Series(parse_discharge_dx(x)))
    prim_sec.columns = ["Primary_Diagnosis", "Secondary_Diagnosis"]

    # Merge & Save
    df_out = pd.concat([df, prim_sec], axis=1)
    df_out.to_csv(output_file, index=False, encoding=encoding)
    print(f"✅ Cleaned file saved as: {output_file}")

if __name__ == "__main__":
    main()