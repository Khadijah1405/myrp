#!/usr/bin/env python3
"""
Unified ICD Code Prediction System
- Combines dataset creation, version detection, and inference
- Handles both ICD-9 and ICD-10 with proper version separation
- Uses improved candidate retrieval and evaluation
"""

import os
import re
import json
import time
import pandas as pd
import numpy as np
from datetime import datetime
from typing import List, Dict, Set, Optional, Tuple
from collections import Counter
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from unsloth import FastLanguageModel
    UNSLOTH_OK = True
except Exception as e:
    print("Unsloth not installed:", e)
    UNSLOTH_OK = False

# ========================================================================================
# UTILITIES
# ========================================================================================

def parse_icd_codes(icd_codes) -> List[str]:
    """Parse ICD codes from comma-separated format"""
    if pd.isna(icd_codes):
        return []
    
    try:
        if isinstance(icd_codes, str):
            codes = [code.strip() for code in icd_codes.split(',')]
            valid_codes = []
            for code in codes:
                code = code.strip()
                if code and len(code) > 1:
                    valid_codes.append(code)
            return list(dict.fromkeys(valid_codes))
        return []
    except Exception as e:
        print(f"Parse error: {e}")
        return []

def detect_icd_version_smart(code: str) -> str:
    """Smart ICD version detection from code format"""
    if not code:
        return "unknown"
    
    code = str(code).strip().upper()
    
    # ICD-9: numeric, V/E codes, usually 3-5 chars
    if (code.replace('.', '').isdigit() and len(code) <= 6) or \
       (code.startswith(('V', 'E')) and len(code) <= 6):
        return "ICD-9"
    
    # ICD-10: alphanumeric, often starts with letter
    elif len(code) >= 3 and any(c.isalpha() for c in code):
        return "ICD-10"
    
    return "ICD-9" if len(code) <= 5 else "ICD-10"

def detect_version_from_codes(codes) -> str:
    """Detect ICD version from a list of codes"""
    icd9_count = 0
    icd10_count = 0
    
    for code in codes:
        version = detect_icd_version_smart(code)
        if version == "ICD-9":
            icd9_count += 1
        elif version == "ICD-10":
            icd10_count += 1
    
    if icd9_count > icd10_count:
        return "ICD-9"
    elif icd10_count > icd9_count:
        return "ICD-10"
    else:
        return "mixed"

def load_official_ccs_taxonomy(hcup_csv_path: str) -> Dict[str, Set[str]]:
    """Load official ICD codes separated by version"""
    print(f"Loading ICD codes from: {hcup_csv_path}")
    
    df = pd.read_csv(hcup_csv_path)
    codes_by_version = {"ICD-9": set(), "ICD-10": set(), "all": set()}
    
    for idx, row in df.iterrows():
        icd_code = row.get('icd_code', '')
        source = row.get('source', '')
        
        if pd.notna(icd_code) and str(icd_code).strip():
            # Clean the code - remove quotes
            code = str(icd_code).strip().strip("'\"")
            if code and len(code) > 1:
                if 'ICD9' in str(source):
                    codes_by_version["ICD-9"].add(code)
                elif 'ICD10' in str(source):
                    codes_by_version["ICD-10"].add(code)
                
                codes_by_version["all"].add(code)
    
    print(f"Loaded ICD-9: {len(codes_by_version['ICD-9'])}, ICD-10: {len(codes_by_version['ICD-10'])}")
    return codes_by_version

# ========================================================================================
# TEXT PROCESSING
# ========================================================================================

def remove_discharge_sections(text):
    """Remove discharge-related sections that cause label leakage"""
    if pd.isna(text) or text == '':
        return text
    
    text = str(text)
    discharge_patterns = [
        r'Discharge Medications?:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
        r'Discharge Diagnosis:.*?(?=\n\n|\n[A-Z][a-z]+:|$)', 
        r'Discharge Instructions?:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
        r'Follow-?up Instructions?:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
        r'Discharge Disposition:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
        r'Discharge Condition:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
        r'Discharge Summary:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
        r'Assessment and Plan:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
        r'Assessment/Plan:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
        r'Plan:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
    ]
    
    cleaned_text = text
    for pattern in discharge_patterns:
        cleaned_text = re.sub(pattern, '', cleaned_text, flags=re.IGNORECASE | re.DOTALL)
    
    cleaned_text = re.sub(r'\n\s*\n', '\n\n', cleaned_text)
    cleaned_text = re.sub(r'\s+', ' ', cleaned_text)
    return cleaned_text.strip()

def extract_clinical_sections(clinical_text: str) -> str:
    """Extract clinical sections with priority weighting"""
    section_char_limits = {
        'Chief Complaint': 150,
        'History of Present Illness': 1000,
        'Physical Exam': 700,
        'Past Medical History': 700,
        'Pertinent Results': 700   
    }

    sections_found = {}
    for section_name in section_char_limits.keys():
        patterns = [f"{section_name}:", f"**{section_name}**:", f"{section_name.upper()}:"]
        
        for pattern in patterns:
            match = re.search(f"{re.escape(pattern)}(.*?)(?=(?:{'|'.join(re.escape(s+':') for s in section_char_limits.keys())})|$)", 
                            clinical_text, re.IGNORECASE | re.DOTALL)
            if match:
                content = match.group(1).strip()
                if content and len(content) > 10:
                    sections_found[section_name] = content[:section_char_limits[section_name]]
                break
    
    priority_sections = ['Chief Complaint', 'History of Present Illness', 'Pertinent Results', 'Physical Exam', 'Past Medical History']
    clinical_parts = []
    
    for section in priority_sections:
        if section in sections_found:
            content = sections_found[section]
            section_text = f"{section}: {content}"
            clinical_parts.append(section_text)
    
    if clinical_parts:
        return " | ".join(clinical_parts)
    else:
        clean = re.sub(r'\*\*([^*]+)\*\*', r'\1', clinical_text)
        return clean

# ========================================================================================
# VERSION-AWARE RETRIEVAL
# ========================================================================================

class VersionAwareCCSRetriever:
    """Version-aware BERT-based retrieval"""
    
    def __init__(self, codes_by_version: Dict[str, Set[str]]):
        self.codes_by_version = codes_by_version
        self.icd9_codes = list(codes_by_version["ICD-9"])
        self.icd10_codes = list(codes_by_version["ICD-10"])
        self.all_codes = list(codes_by_version["all"])
        
        print("Loading sentence transformer model...")
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2")
        
        print("Computing embeddings for version-specific codes...")
        
        if self.icd9_codes:
            self.icd9_embeddings = self.encoder.encode(
                self.icd9_codes, show_progress_bar=True, normalize_embeddings=True
            )
        else:
            self.icd9_embeddings = None
            
        if self.icd10_codes:
            self.icd10_embeddings = self.encoder.encode(
                self.icd10_codes, show_progress_bar=True, normalize_embeddings=True
            )
        else:
            self.icd10_embeddings = None
        
        print("Embeddings ready")
    
    def get_candidates_by_version(self, clinical_text: str, target_version: str, top_k: int = 50) -> List[str]:
        """Get candidates strictly filtered by version"""
        
        if not clinical_text:
            if target_version == "ICD-9" and self.icd9_codes:
                return self.icd9_codes[:top_k]
            elif target_version == "ICD-10" and self.icd10_codes:
                return self.icd10_codes[:top_k]
            else:
                return self.all_codes[:top_k]
        
        clean_text = re.sub(r'\*\*([^*]+)\*\*', r'\1', clinical_text)
        clean_text = re.sub(r'\s+', ' ', clean_text.strip())
        text_embedding = self.encoder.encode([clean_text], normalize_embeddings=True)
        
        if target_version == "ICD-9" and self.icd9_embeddings is not None:
            similarities = cosine_similarity(text_embedding, self.icd9_embeddings).flatten()
            top_indices = np.argsort(similarities)[::-1][:top_k]
            return [self.icd9_codes[i] for i in top_indices]
            
        elif target_version == "ICD-10" and self.icd10_embeddings is not None:
            similarities = cosine_similarity(text_embedding, self.icd10_embeddings).flatten()
            top_indices = np.argsort(similarities)[::-1][:top_k]
            return [self.icd10_codes[i] for i in top_indices]
        
        else:
            # Mixed or fallback
            candidates = []
            if self.icd9_embeddings is not None:
                sim9 = cosine_similarity(text_embedding, self.icd9_embeddings).flatten()
                top9 = np.argsort(sim9)[::-1][:top_k//2]
                candidates.extend([self.icd9_codes[i] for i in top9])
            
            if self.icd10_embeddings is not None:
                sim10 = cosine_similarity(text_embedding, self.icd10_embeddings).flatten()
                top10 = np.argsort(sim10)[::-1][:top_k//2]
                candidates.extend([self.icd10_codes[i] for i in top10])
            
            return candidates[:top_k]

# ========================================================================================
# EVALUATION
# ========================================================================================

def evaluate_prediction(prediction: str, valid_targets: List[str]) -> Dict:
    """Enhanced evaluation with fuzzy matching for ICD codes"""
    pred_clean = prediction.strip().strip("'\"").upper()
    targets_clean = [t.strip().strip("'\"").upper() for t in valid_targets if t]
    
    if not pred_clean or not targets_clean:
        return {'exact_match': False, 'similarity': 0.0}
    
    # Check exact matches
    for target in targets_clean:
        if pred_clean == target:
            return {'exact_match': True, 'similarity': 1.0, 'matched_target': target}
    
    # Check partial matches (remove dots)
    for target in targets_clean:
        pred_no_dot = pred_clean.replace('.', '')
        target_no_dot = target.replace('.', '')
        if pred_no_dot == target_no_dot:
            return {'exact_match': True, 'similarity': 1.0, 'matched_target': target}
    
    # Check prefix matches
    best_similarity = 0.0
    best_target = None
    
    for target in targets_clean:
        if len(pred_clean) >= 3 and len(target) >= 3:
            if pred_clean.startswith(target[:3]) or target.startswith(pred_clean[:3]):
                similarity = min(len(pred_clean), len(target)) / max(len(pred_clean), len(target))
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_target = target
    
    return {
        'exact_match': False,
        'similarity': best_similarity,
        'matched_target': best_target if best_similarity > 0.7 else None
    }

# ========================================================================================
# UNIFIED ICD PREDICTION SYSTEM
# ========================================================================================

class UnifiedICDPredictionSystem:
    """Unified system for ICD code prediction"""
    
    def __init__(self, hcup_mappings_csv: str):
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load components
        self.codes_by_version = load_official_ccs_taxonomy(hcup_mappings_csv)
        self.retriever = VersionAwareCCSRetriever(self.codes_by_version)
        
        print(f"Unified ICD Prediction System initialized")
        print(f"Device: {self.device}")
    
    def load_model(self):
        """Load LLM model"""
        if not UNSLOTH_OK:
            print("Error: Unsloth required for LLM inference")
            return False
        
        print("Loading LLM model...")
        try:
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name="unsloth/llama-3-8b-bnb-4bit",
                max_seq_length=2048,
                dtype=None,
                load_in_4bit=True,
                device_map="auto",
            )
            
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            
            self.tokenizer.padding_side = "left"
            FastLanguageModel.for_inference(self.model)
            self.model.eval()
            torch.set_grad_enabled(False)
            
            print("Model loaded successfully")
            return True
            
        except Exception as e:
            print(f"Model loading failed: {e}")
            return False
    
    def create_dataset(self, csv_path: str, output_jsonl: str, max_samples: Optional[int] = None):
        """Create QA dataset with proper version detection"""
        print(f"Creating dataset from: {csv_path}")
        
        df = pd.read_csv(csv_path, low_memory=False)
        
        text_columns = [
            'Chief Complaint', 'History of Present Illness', 
            'Past Medical History', 'Physical Exam', 
            'Pertinent Results'
        ]
        
        qa_items = []
        version_stats = {"ICD-9": 0, "ICD-10": 0, "mixed": 0}
        
        for idx, row in df.iterrows():
            if max_samples and len(qa_items) >= max_samples:
                break
            
            # Parse target codes
            valid_targets = parse_icd_codes(row['icd_code'])
            if not valid_targets:
                continue
            
            # Detect version from actual codes
            target_version = detect_version_from_codes(valid_targets)
            version_stats[target_version] += 1
            
            # Create clinical text
            clinical_components = []
            for field in text_columns:
                if field in df.columns and pd.notna(row.get(field)):
                    content = str(row[field]).strip()
                    if content and content.lower() not in ['nan', 'none', '']:
                        clinical_components.append(f"**{field}**: {content}")
            
            if not clinical_components:
                continue
            
            clinical_text = "\n\n".join(clinical_components)
            
            qa_item = {
                "subject_id": int(row['subject_id']) if pd.notna(row['subject_id']) else None,
                "hadm_id": int(row['hadm_id']) if pd.notna(row['hadm_id']) else None,
                "messages": [{"role": "user", "content": clinical_text}],
                "valid_targets": valid_targets,
                "target_diagnosis": valid_targets[0] if valid_targets else '',
                "target_version": target_version
            }
            
            qa_items.append(qa_item)
        
        # Save dataset
        with open(output_jsonl, 'w', encoding='utf-8') as f:
            for item in qa_items:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        
        print(f"Created {len(qa_items)} QA items in {output_jsonl}")
        print(f"Version distribution: {version_stats}")
        
        return qa_items
    
    def create_prompt(self, clinical_text: str, candidates: List[str], target_version: str) -> str:
        """Create version-specific prompt"""
        
        max_candidates = 25
        current_candidates = candidates[:max_candidates]
        
        if len(clinical_text) > 1000:
            clinical_text = clinical_text[:1000]
        
        if target_version == "ICD-9":
            examples = "ICD-9 format: 250.00, 401.9, 486, 5723 (numeric)"
            instruction = "Select the ICD-9 code"
        elif target_version == "ICD-10":
            examples = "ICD-10 format: E11.9, I10, J18.9, G3183 (alphanumeric)"
            instruction = "Select the ICD-10 code"
        else:
            examples = "Examples: 250.00, I10, G3183"
            instruction = "Select the most appropriate code"
        
        prompt = f"""Medical diagnosis coding. {instruction}.

{examples}

CLINICAL CASE:
{clinical_text}

CODE OPTIONS:"""
        
        for i, code in enumerate(current_candidates):
            clean_code = code.strip().strip("'\"")
            prompt += f"\n{i+1:2d}. {clean_code}"
        
        prompt += f"\n\nSelect number (1-{len(current_candidates)}):\nAnswer:"
        
        return prompt
    
    def llm_predict(self, clinical_text: str, candidates: List[str], target_version: str) -> str:
        """Get LLM prediction"""
        if not self.model:
            return ""
        
        try:
            prompt = self.create_prompt(clinical_text, candidates, target_version)
            
            inputs = self.tokenizer(prompt, return_tensors="pt", max_length=1800, truncation=True)
            
            if self.device == "cuda":
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=5,
                    temperature=0.1,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id
                )
            
            response = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:], 
                skip_special_tokens=True
            ).strip()
            
            # Parse response
            numbers = re.findall(r'\b(\d+)\b', response)
            for num_str in numbers:
                try:
                    num = int(num_str)
                    if 1 <= num <= len(candidates):
                        return candidates[num - 1].strip().strip("'\"")
                except ValueError:
                    continue
            
            return ""
            
        except Exception as e:
            print(f"LLM prediction error: {e}")
            return ""
    
    def predict_one(self, qa_item: Dict) -> Tuple[str, bool]:
        """Predict one sample"""
        
        # Extract clinical text
        messages = qa_item.get("messages", [])
        clinical_text = ""
        for message in messages:
            if message.get("role") == "user":
                clinical_text = message.get("content", "")
                break
        
        if not clinical_text:
            return "", False
        
        # Process text
        clinical_text = remove_discharge_sections(clinical_text)
        processed_text = extract_clinical_sections(clinical_text)
        
        # Get target version
        target_version = qa_item.get("target_version", "mixed")
        
        # Get version-specific candidates
        candidates = self.retriever.get_candidates_by_version(processed_text, target_version)
        
        # LLM prediction
        prediction = self.llm_predict(processed_text, candidates, target_version)
        
        return prediction, bool(prediction)
    
    def run_full_pipeline(self, input_csv: str, max_samples: int = 500):
        """Run the complete pipeline"""
        
        print("UNIFIED ICD CODE PREDICTION SYSTEM")
        print("=" * 50)
        
        # Step 1: Create dataset
        dataset_file = "unified_qa_dataset.jsonl"
        qa_items = self.create_dataset(input_csv, dataset_file, max_samples)
        
        # Step 2: Load model
        if not self.load_model():
            print("Cannot proceed without LLM model")
            return []
        
        # Step 3: Run inference
        results = []
        stats = {
            'exact_matches': 0, 'llm_success': 0, 'total': 0,
            'icd9_correct': 0, 'icd10_correct': 0, 'mixed_correct': 0,
            'icd9_total': 0, 'icd10_total': 0, 'mixed_total': 0
        }
        
        print(f"\nProcessing {len(qa_items)} samples...")
        t0 = time.time()
        
        for i, qa_item in enumerate(qa_items):
            try:
                prediction, llm_worked = self.predict_one(qa_item)
                
                # Evaluate
                valid_targets = qa_item.get("valid_targets", [])
                target_version = qa_item.get("target_version", "mixed")
                eval_result = evaluate_prediction(prediction, valid_targets)
                
                # Debug output for first few samples
                if i < 5:
                    # Check if target is in the candidates we would retrieve
                    clinical_text = qa_item.get("messages", [{}])[0].get("content", "")
                    processed_text = extract_clinical_sections(remove_discharge_sections(clinical_text))
                    candidates = self.retriever.get_candidates_by_version(processed_text, target_version, 50)
                    
                    target_in_candidates = any(target.strip().strip("'\"").upper() in 
                                             [c.strip().strip("'\"").upper() for c in candidates] 
                                             for target in valid_targets)
                    
                    print(f"Debug {i}: Target={valid_targets[0] if valid_targets else 'None'} | Version={target_version} | In candidates={target_in_candidates} | Pred={prediction}")
                
                # Update stats
                stats['total'] += 1
                if llm_worked:
                    stats['llm_success'] += 1
                if eval_result.get('exact_match'):
                    stats['exact_matches'] += 1
                    if target_version == "ICD-9":
                        stats['icd9_correct'] += 1
                    elif target_version == "ICD-10":
                        stats['icd10_correct'] += 1
                    else:
                        stats['mixed_correct'] += 1
                
                if target_version == "ICD-9":
                    stats['icd9_total'] += 1
                elif target_version == "ICD-10":
                    stats['icd10_total'] += 1
                else:
                    stats['mixed_total'] += 1
                
                result = {
                    "idx": i,
                    "prediction": prediction,
                    "valid_targets": valid_targets,
                    "target_version": target_version,
                    "exact_match": eval_result.get('exact_match', False),
                    "similarity": eval_result.get('similarity', 0.0),
                    "llm_worked": llm_worked
                }
                
                results.append(result)
                
                # Progress
                if (i + 1) % 100 == 0:
                    status = "✓" if eval_result.get('exact_match') else "✗"
                    print(f"[{i+1:3d}/{len(qa_items):3d}] {status} {target_version}")
                
            except Exception as e:
                print(f"Error on sample {i}: {e}")
                results.append({"idx": i, "error": str(e)})
        
        # Calculate metrics
        total = stats['total']
        exact_accuracy = stats['exact_matches'] / total if total > 0 else 0
        icd9_accuracy = stats['icd9_correct'] / stats['icd9_total'] if stats['icd9_total'] > 0 else 0
        icd10_accuracy = stats['icd10_correct'] / stats['icd10_total'] if stats['icd10_total'] > 0 else 0
        
        # Save results
        output_data = {
            "results": results,
            "summary": {
                "total_samples": total,
                "exact_matches": stats['exact_matches'],
                "exact_accuracy": exact_accuracy,
                "icd9_accuracy": icd9_accuracy,
                "icd10_accuracy": icd10_accuracy,
                "icd9_samples": stats['icd9_total'],
                "icd10_samples": stats['icd10_total'],
                "mixed_samples": stats['mixed_total'],
                "processing_time": time.time() - t0
            }
        }
        
        output_file = "unified_results.json"
        with open(output_file, "w") as f:
            json.dump(output_data, f, indent=2)
        
        print(f"\nFINAL RESULTS:")
        print(f"Overall accuracy: {stats['exact_matches']}/{total} ({exact_accuracy*100:.1f}%)")
        print(f"ICD-9 accuracy: {stats['icd9_correct']}/{stats['icd9_total']} ({icd9_accuracy*100:.1f}%)")
        print(f"ICD-10 accuracy: {stats['icd10_correct']}/{stats['icd10_total']} ({icd10_accuracy*100:.1f}%)")
        print(f"Results saved to: {output_file}")
        
        return results

# ========================================================================================
# MAIN
# ========================================================================================

def main():
    """Main function"""
    
    config = {
        'hcup_mappings': os.environ.get("HCUP_MAPPINGS", "final_hcup_mappings.csv"),
        'input_csv': os.environ.get("INPUT_CSV", "textfinal_hcup_categories_FIXED.csv"),
        'max_samples': int(os.environ.get("MAX_SAMPLES", "500"))
    }
    
    print("UNIFIED ICD CODE PREDICTION")
    print("Configuration:", config)
    
    try:
        system = UnifiedICDPredictionSystem(config['hcup_mappings'])
        results = system.run_full_pipeline(config['input_csv'], config['max_samples'])
        return len(results) > 0
        
    except Exception as e:
        print(f"Error: {e}")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)