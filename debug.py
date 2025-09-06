#!/usr/bin/env python3
"""
Medical CCS Dataset Creator (Fixed for Actual CSV Structure)

Now correctly handles the actual CSV column structure:
- Uses proper column names from the real CSV
- Extracts clinical text from the correct fields
- Uses 'hcup_primary_description' as the target
- Properly handles the structured medical record format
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

    # Remove sections that leak diagnosis information
    patterns = [
        # Discharge sections
        r'(?i)discharge medications?:.*?(?=\n[a-zA-Z][^:\n]*:|\n\n|\Z)',
        r'(?i)discharge diagnosis(?:es)?:.*?(?=\n[a-zA-Z][^:\n]*:|\n\n|\Z)', 
        r'(?i)discharge instructions?:.*?(?=\n[a-zA-Z][^:\n]*:|\n\n|\Z)',
        r'(?i)discharge disposition:.*?(?=\n[a-zA-Z][^:\n]*:|\n\n|\Z)',
        r'(?i)discharge condition:.*?(?=\n[a-zA-Z][^:\n]*:|\n\n|\Z)',
        
        # Assessment/Plan sections that reveal diagnosis
        r'(?i)assessment(?: and)?(?:/)?\s*plan:.*?(?=\n[a-zA-Z][^:\n]*:|\n\n|\Z)',
        r'(?i)impression:.*?(?=\n[a-zA-Z][^:\n]*:|\n\n|\Z)',
        r'(?i)plan:.*?(?=\n[a-zA-Z][^:\n]*:|\n\n|\Z)',
        
        # Hospital course sections that often contain diagnoses
        r'(?i)brief hospital course:.*?(?=\n[a-zA-Z][^:\n]*:|\n\n|\Z)',
        r'(?i)hospital course:.*?(?=\n[a-zA-Z][^:\n]*:|\n\n|\Z)',
    ]
    
    for pat in patterns:
        t = re.sub(pat, '', t, flags=re.DOTALL)

    # Clean whitespace
    t = re.sub(r'\r\n?', '\n', t)
    t = re.sub(r'\n{3,}', '\n\n', t)
    t = re.sub(r'[ \t]{2,}', ' ', t)

    return t.strip()

def clean_clinical_text(text: str) -> str:
    """Clean and normalize clinical text."""
    if not isinstance(text, str):
        return ""
    
    # Remove obvious data artifacts
    text = re.sub(r'_+', ' ', text)  # Remove underscores
    text = re.sub(r'\*+', ' ', text)  # Remove asterisks
    text = re.sub(r'#+', ' ', text)   # Remove hash symbols
    
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    
    return text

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
    """Build the Llama-style chat message with system/user/assistant blocks."""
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
        return max(1, len(str(s)) // 4)
    return len(tok(s, add_special_tokens=False)["input_ids"])

def trim_to_tokens(text: str, tok, max_tokens: int) -> str:
    """Trim text to max_tokens using tokenizer."""
    if not isinstance(text, str):
        return text
    if tok is None:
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
        token_reserve: int = 900,
        min_text_len: int = 100,
        include_clinical_text_in_qa: bool = False,
        val_split: float = 0.15,
        output_dir: str = "./medical_datasets",
    ):
        self.csv_path = csv_path
        self.base_model = base_model
        self.max_seq_len = max_seq_len
        self.token_reserve = token_reserve
        self.min_text_len = min_text_len
        self.include_clinical_text_in_qa = include_clinical_text_in_qa
        self.val_split = val_split
        self.output_dir = output_dir
        self.df: pd.DataFrame = None
        self.tok = get_tokenizer(base_model)

    def load_data(self):
        print(f"Loading data from: {self.csv_path}")
        self.df = pd.read_csv(self.csv_path, low_memory=False)
        print(f"Loaded {len(self.df)} records")
        print(f"Available columns: {list(self.df.columns)}")

        # Safe numeric conversion for IDs
        for col in ('subject_id', 'hadm_id'):
            if col in self.df.columns:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce')

    def _extract_clinical_text_from_row(self, row: pd.Series) -> str:
        """
        Extract clinical text from CSV row using the actual column structure.
        Debug version to see what's actually in each column.
        """
        
        clinical_sections = []
        
        # Define the clinical text columns - using exact CSV column names
        clinical_columns = [
            'Chief Complaint',
            'History of Present Illness',  
            'Past Medical History',
            'Physical Exam',
            'Pertinent Results'
        ]
        
        # Debug: print what's actually in each column for the first few rows
        if len(clinical_sections) == 0:  # Only print for first processed row
            print(f"\n=== DEBUG: Row content for subject_id {row.get('subject_id', 'unknown')} ===")
            for col in clinical_columns:
                if col in self.df.columns:
                    content = row.get(col, '')
                    content_preview = str(content)[:100] if pd.notna(content) else 'NaN'
                    print(f"{col}: {content_preview}")
            print("=" * 60)
        
        for column_name in clinical_columns:
            if column_name in self.df.columns and pd.notna(row.get(column_name)):
                raw_content = str(row[column_name]).strip()
                if raw_content and raw_content.lower() not in ('nan', 'none', 'n/a', ''):
                    # Check if content already has section header
                    if raw_content.startswith(column_name + ':'):
                        # Content already has header, use as-is but clean
                        content = clean_clinical_text(raw_content)
                    else:
                        # Add header to content
                        content = f"{column_name}: {clean_clinical_text(raw_content)}"
                    
                    # Remove discharge sections that might leak diagnosis
                    content = remove_discharge_sections(content)
                    if len(content) > 10:  # Only include substantial content
                        clinical_sections.append(content)
        
        if not clinical_sections:
            return ""
        
        # Combine all sections with separators
        combined_text = " | ".join(clinical_sections)
        
        # Final cleanup
        combined_text = re.sub(r'\s+', ' ', combined_text)
        combined_text = re.sub(r'\|+', '|', combined_text)
        
        return combined_text.strip()

    def process_records(self) -> List[Dict]:
        print("Processing records...")
        processed: List[Dict] = []
        skipped = {'no_target': 0, 'no_text': 0, 'too_short': 0}

        # Based on your CSV structure, the target should be 'hcup_primary_description'
        target_col = 'hcup_primary_description'
        if target_col not in self.df.columns:
            print(f"Available columns: {list(self.df.columns)}")
            raise ValueError(f"Target column '{target_col}' not found in CSV")
        
        print(f"Using target column: '{target_col}'")

        max_clinical_tokens = max(256, self.max_seq_len - self.token_reserve)

        for idx, row in self.df.iterrows():
            # Get target diagnosis
            target = row.get(target_col, '')
            if pd.isna(target) or not str(target).strip():
                skipped['no_target'] += 1
                continue
            target = str(target).strip()

            # Extract clinical text from the structured columns
            clinical_text = self._extract_clinical_text_from_row(row)
            if not clinical_text:
                skipped['no_text'] += 1
                continue
                
            if len(clinical_text) < self.min_text_len:
                skipped['too_short'] += 1
                continue

            # Token-aware trimming
            clinical_text = trim_to_tokens(clinical_text, self.tok, max_clinical_tokens)

            prompt_variant = idx % 4
            qa_text = create_qa_format(
                clinical_text,
                target,
                prompt_variant=prompt_variant,
                include_clinical_text_in_qa=self.include_clinical_text_in_qa,
            )

            record = {
                'subject_id': int(row['subject_id']) if ('subject_id' in row and pd.notna(row['subject_id'])) else None,
                'hadm_id': int(row['hadm_id']) if ('hadm_id' in row and pd.notna(row['hadm_id'])) else None,
                'clinical_text': clinical_text,
                'target': target,
                'qa_format': qa_text,
                'text_length': len(clinical_text),
                'prompt_variant': prompt_variant,
            }
            processed.append(record)

            if (idx + 1) % 500 == 0:
                print(f"Processed {idx + 1}/{len(self.df)} records...")

        print("Processing complete:")
        print(f"  Valid records: {len(processed)}")
        print(f"  Skipped - no target: {skipped['no_target']}")
        print(f"  Skipped - no text: {skipped['no_text']}")
        print(f"  Skipped - too short: {skipped['too_short']}")
        
        if processed:
            print(f"\nSample processed record:")
            sample = processed[0]
            print(f"  Subject ID: {sample['subject_id']}")
            print(f"  Target: {sample['target']}")
            print(f"  Text length: {sample['text_length']}")
            print(f"  Clinical text preview: {sample['clinical_text'][:300]}...")
            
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
        
        # Show distribution
        top10 = pd.Series([d['target'] for d in train_data]).value_counts().head(10)
        print("\nTop 10 targets in training set:")
        for k, v in top10.items():
            print(f"  '{k}': {v}")
        
        return train_data, val_data

    def save(self, train_data: List[Dict], val_data: List[Dict]) -> Tuple[str, str, str]:
        os.makedirs(self.output_dir, exist_ok=True)

        train_path = os.path.join(self.output_dir, "train_dataset.json")
        val_path = os.path.join(self.output_dir, "val_dataset.json")

        with open(train_path, "w", encoding="utf-8") as f:
            json.dump(train_data, f, indent=2, ensure_ascii=False)
        with open(val_path, "w", encoding="utf-8") as f:
            json.dump(val_data, f, indent=2, ensure_ascii=False)

        # Create evaluation dataset (without answers)
        eval_records = []
        for d in val_data:
            qa = d.get("qa_format", "")
            hdr = "<|start_header_id|>assistant"
            if hdr in qa:
                qa_prompt = qa.split(hdr, 1)[0] + hdr + "<|end_header_id|>\n\n"
            else:
                qa_prompt = qa

            eval_records.append({
                "subject_id": d.get("subject_id"),
                "hadm_id": d.get("hadm_id"),
                "clinical_text": d.get("clinical_text"),
                "target": d.get("target"),
                "qa_prompt": qa_prompt,
            })

        eval_path = os.path.join(self.output_dir, "eval_dataset.json")
        with open(eval_path, "w", encoding="utf-8") as f:
            json.dump(eval_records, f, indent=2, ensure_ascii=False)

        # Summary statistics
        all_data = train_data + val_data
        summary = {
            "total_records": len(all_data),
            "train_records": len(train_data),
            "val_records": len(val_data),
            "unique_targets": len(set(d['target'] for d in all_data)),
            "avg_text_length": float(sum(d['text_length'] for d in all_data) / len(all_data)),
            "target_distribution_top20": pd.Series([d['target'] for d in train_data]).value_counts().head(20).to_dict(),
            "qa_token_stats": self._qa_token_stats_sample(train_data),
        }
        
        summary_path = os.path.join(self.output_dir, "dataset_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print("\nDatasets saved:")
        print(f"  Training:     {train_path}")
        print(f"  Validation:   {val_path}")
        print(f"  Evaluation:   {eval_path}")
        print(f"  Summary:      {summary_path}")

        return train_path, val_path, summary_path

    def _qa_token_stats_sample(self, data: List[Dict], sample_n: int = 1000) -> Dict:
        """Calculate token statistics for QA prompts."""
        if not data:
            return {}
        subset = data[:min(sample_n, len(data))]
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
        print(f"\nDataset creation complete! Train={len(train)}, Val={len(val)}")
        return True


def main():
    csv_file = "textfinal_hcup_categories_FIXEDsmall.csv"
    output_dir = "./medical_datasets"
    base_model = "unsloth/llama-3-8b-bnb-4bit"
    max_seq_len = 8192
    token_reserve = 900
    include_clinical_text_in_qa = False
    val_split = 0.15
    min_text_len = 100

    print("CORRECTED MEDICAL CCS DATASET CREATOR")
    print("=" * 45)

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
    
    success = creator.run()
    return 0 if success else 1


if __name__ == "__main__":
    exit(main())