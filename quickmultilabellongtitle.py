#!/usr/bin/env python3
"""
Simplified LLM Medical CCS Inference System
- LLM inference only (no embedding fallback)
- Essential columns only
- Intelligent section extraction
- Clean, straightforward implementation
- Updated to use long_title column as target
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
# SIMPLE UTILITIES
# ========================================================================================

def normalize_ccs_label(s: str) -> str:
    """Simple normalization for CCS labels"""
    if not s:
        return ""
    normalized = s.strip().lower()
    normalized = re.sub(r'\s+', ' ', normalized)
    normalized = re.sub(r'[^\w\s;,()-]', '', normalized)
    return normalized

def parse_long_title_descriptions(long_title) -> List[str]:
    """Parse long_title descriptions from pipe-separated format"""
    if pd.isna(long_title):
        return []
    
    try:
        if isinstance(long_title, str):
            # Split by pipe separator
            categories = [cat.strip() for cat in long_title.split('|')]
            
            # Filter valid categories
            valid_categories = []
            for cat in categories:
                normalized = normalize_ccs_label(cat)
                if normalized and len(normalized) > 3:
                    valid_categories.append(normalized)
            
            return list(dict.fromkeys(valid_categories))  # Remove duplicates
        return []
    except Exception as e:
        print(f"Parse error: {e}")
        return []

def load_official_ccs_taxonomy(hcup_csv_path: str) -> Set[str]:
    """Load official CCS categories"""
    print(f"Loading CCS taxonomy from: {hcup_csv_path}")
    
    df = pd.read_csv(hcup_csv_path)
    categories = set()
    
    for idx, row in df.iterrows():
        category = row.get('icd_description', '')
        if pd.notna(category) and str(category).strip():
            normalized = normalize_ccs_label(str(category))
            if normalized and len(normalized) > 3:
                categories.add(normalized)
    
    print(f"Loaded {len(categories)} CCS categories")
    return categories

# ========================================================================================
# SIMPLIFIED RETRIEVAL
# ========================================================================================

class SimpleCCSRetriever:
    """Simple BERT-based retrieval for candidates"""
    
    def __init__(self, official_categories: Set[str]):
        self.official_categories = list(official_categories)
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2")
        
        print("Computing category embeddings...")
        self.category_embeddings = self.encoder.encode(
            self.official_categories,
            show_progress_bar=True,
            normalize_embeddings=True
        )
        print("Embeddings ready")
    
    def get_candidates(self, clinical_text: str, top_k: int = 25) -> List[str]:
        """Get top candidates using hybrid BERT + keyword matching"""
        if not clinical_text:
            return self.official_categories[:top_k]
        
        # Clean text
        clean_text = re.sub(r'\*\*([^*]+)\*\*', r'\1', clinical_text)
        clean_text = re.sub(r'\s+', ' ', clean_text.strip()).lower()
        
        # Extract key medical terms
        medical_keywords = set()
        important_terms = [
            'diabetes', 'hypertension', 'copd', 'pneumonia', 'sepsis', 'failure', 'infection',
            'bleeding', 'hemorrhage', 'fracture', 'injury', 'cancer', 'tumor', 'carcinoma',
            'hepatitis', 'cirrhosis', 'liver', 'kidney', 'renal', 'cardiac', 'heart',
            'stroke', 'asthma', 'chronic', 'acute', 'obstruction', 'disease', 'syndrome',
            'disorder', 'delirium', 'dementia', 'depression', 'anxiety', 'psychosis'
        ]
        
        for term in important_terms:
            if term in clean_text:
                medical_keywords.add(term)
        
        # BERT similarity scoring
        text_embedding = self.encoder.encode([clean_text], normalize_embeddings=True)
        bert_similarities = cosine_similarity(text_embedding, self.category_embeddings).flatten()
        
        # Keyword-based scoring
        keyword_scores = np.zeros(len(self.official_categories))
        if medical_keywords:
            for i, category in enumerate(self.official_categories):
                category_lower = category.lower()
                keyword_matches = sum(1 for keyword in medical_keywords if keyword in category_lower)
                keyword_scores[i] = keyword_matches / len(medical_keywords)
        
        # Combine scores (70% BERT + 30% keyword matching)
        combined_scores = 0.7 * bert_similarities + 0.3 * keyword_scores
        
        # Return top candidates
        top_indices = np.argsort(combined_scores)[::-1][:top_k]
        return [self.official_categories[i] for i in top_indices]

# ========================================================================================
# INTELLIGENT CLINICAL TEXT EXTRACTION
# ========================================================================================
def remove_discharge_sections(text):
    """Remove discharge-related sections that cause label leakage"""
    if pd.isna(text) or text == '':
        return text
    
    text = str(text)
    
    # Define patterns to remove (case-insensitive, multiline)
    discharge_patterns = [
        r'Discharge Medications?:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
        r'Discharge Diagnosis:.*?(?=\n\n|\n[A-Z][a-z]+:|$)', 
        r'Discharge Instructions?:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
        r'Follow-?up Instructions?:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
        r'Discharge Disposition:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
        r'Discharge Condition:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
        r'Discharge Summary:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
        # Also remove assessment/plan which often contains diagnosis
        r'Assessment and Plan:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
        r'Assessment/Plan:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
        r'Plan:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
    ]
    
    cleaned_text = text
    for pattern in discharge_patterns:
        cleaned_text = re.sub(pattern, '', cleaned_text, flags=re.IGNORECASE | re.DOTALL)
    
    # Clean up extra whitespace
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

    # Find sections
    sections_found = {}
    for section_name in section_char_limits.keys():
        patterns = [
            f"{section_name}:",
            f"**{section_name}**:",
            f"{section_name.upper()}:"
        ]
        
        for pattern in patterns:
            # Look for section content
            match = re.search(f"{re.escape(pattern)}(.*?)(?=(?:{'|'.join(re.escape(s+':') for s in section_char_limits.keys())})|$)", 
                            clinical_text, re.IGNORECASE | re.DOTALL)
            if match:
                content = match.group(1).strip()
                if content and len(content) > 10:
                    sections_found[section_name] = content[:section_char_limits[section_name]]
                break
    
    # Build output in priority order
    priority_sections = [
        'Chief Complaint',
        'History of Present Illness', 
        'Pertinent Results',
        'Physical Exam',
        'Past Medical History'

    ]
    
    clinical_parts = []
    
    for section in priority_sections:
        if section in sections_found:
            content = sections_found[section]
            section_text = f"{section}: {content}"
            clinical_parts.append(section_text)
    
    if clinical_parts:
        return " | ".join(clinical_parts)
    else:
        # Fallback to simple cleaning (no truncation)
        clean = re.sub(r'\*\*([^*]+)\*\*', r'\1', clinical_text)
        return clean

# ========================================================================================
# SIMPLE EVALUATION
# ========================================================================================

def evaluate_prediction(prediction: str, valid_targets: List[str]) -> Dict:
    """Enhanced evaluation with better similarity scoring"""
    pred_norm = normalize_ccs_label(prediction)
    targets_norm = [normalize_ccs_label(t) for t in valid_targets if t]
    
    if not pred_norm or not targets_norm:
        return {'exact_match': False, 'similarity': 0.0, 'semantic_match': False}
    
    # Check exact matches
    for target in targets_norm:
        if pred_norm == target:
            return {'exact_match': True, 'similarity': 1.0, 'semantic_match': True, 'matched_target': target}
    
    # Enhanced similarity scoring
    best_similarity = 0.0
    best_target = None
    semantic_match = False
    
    for target in targets_norm:
        words_pred = set(pred_norm.split())
        words_target = set(target.split())
        
        if words_pred and words_target:
            # Jaccard similarity (intersection over union)
            intersection = len(words_pred & words_target)
            union = len(words_pred | words_target)
            jaccard = intersection / union if union > 0 else 0.0
            
            # Key medical terms overlap (weighted more heavily)
            medical_keywords = {'hepatitis', 'cirrhosis', 'liver', 'ascites', 'failure', 'coma', 'chronic', 'alcoholic', 'viral', 'unspecified'}
            pred_medical = words_pred & medical_keywords
            target_medical = words_target & medical_keywords
            
            medical_overlap = 0.0
            if pred_medical or target_medical:
                medical_intersection = len(pred_medical & target_medical)
                medical_union = len(pred_medical | target_medical)
                medical_overlap = medical_intersection / medical_union if medical_union > 0 else 0.0
            
            # Combined similarity (60% jaccard + 40% medical terms)
            combined_similarity = 0.6 * jaccard + 0.4 * medical_overlap
            
            if combined_similarity > best_similarity:
                best_similarity = combined_similarity
                best_target = target
                
                # Consider it a semantic match if similarity is high enough
                if combined_similarity >= 0.7:  # Lower threshold for semantic match
                    semantic_match = True
    
    return {
        'exact_match': False,
        'similarity': best_similarity,
        'semantic_match': semantic_match,
        'matched_target': best_target if best_similarity > 0.5 else None
    }

# ========================================================================================
# SIMPLE LLM INFERENCE
# ========================================================================================

class SimpleLLMInference:
    """Simple LLM inference - no fallbacks, essential functionality only"""
    
    def __init__(self, hcup_mappings_csv: str):
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load components
        self.official_categories = load_official_ccs_taxonomy(hcup_mappings_csv)
        self.retriever = SimpleCCSRetriever(self.official_categories)
        
        print(f"Simple LLM Medical CCS System initialized")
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
    
    def create_prompt(self, clinical_text: str, candidates: List[str]) -> str:
        """Create medical reasoning prompt with better instructions"""
        
        # Limit candidates and text to fit in context
        max_candidates = 20
        current_candidates = candidates[:max_candidates]
        
        # Shorten clinical text if needed
        if len(clinical_text) > 2000:
            clinical_text = clinical_text[:2000]
        
        prompt = f"""You are a medical coding expert. Based on the clinical case below, select the MOST SPECIFIC and ACCURATE ICD diagnosis that matches the primary condition.

CLINICAL CASE:
{clinical_text}

DIAGNOSIS OPTIONS:"""
        
        for i, category in enumerate(current_candidates):
            prompt += f"\n{i+1:2d}. {category}"
        
        prompt += f"""\n\nInstructions:
- Focus on the PRIMARY medical condition described
- Choose the most SPECIFIC diagnosis that matches
- Consider key symptoms, test results, and clinical findings
- If multiple conditions are present, prioritize the main/primary one

Select the number (1-{len(current_candidates)}) of the best match:
Answer:"""
        
        return prompt
    
    def llm_predict(self, clinical_text: str, candidates: List[str]) -> str:
        """Get LLM prediction - no fallback"""
        if not self.model:
            return ""
        
        try:
            prompt = self.create_prompt(clinical_text, candidates)
            
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                max_length=1800,
                truncation=True
            )
            
            if self.device == "cuda":
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=10,
                    temperature=0.3,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id
                )
            
            response = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:], 
                skip_special_tokens=True
            ).strip()
            
            # Parse response
            choice_num = self.parse_response(response, len(candidates[:20]))
            
            if 1 <= choice_num <= len(candidates):
                return candidates[choice_num - 1]
            
            return ""
            
        except Exception as e:
            print(f"LLM prediction error: {e}")
            return ""
    
    def parse_response(self, response: str, max_choice: int) -> int:
        """Parse LLM response to extract choice number"""
        if not response:
            return 0
        
        # Look for numbers in response
        numbers = re.findall(r'\b(\d+)\b', response)
        for num_str in numbers:
            try:
                num = int(num_str)
                if 1 <= num <= max_choice:
                    return num
            except ValueError:
                continue
        
        return 0
    
    def predict_one(self, qa_item: Dict) -> Tuple[str, bool]:
        """Predict one sample - returns (prediction, success)"""
        
        # Extract clinical text
        messages = qa_item.get("messages", [])
        clinical_text = ""
        for message in messages:
            if message.get("role") == "user":
                clinical_text = message.get("content", "")
                break
        
        if not clinical_text:
            return "", False
        
        # Remove discharge sections to prevent label leakage
        clinical_text = remove_discharge_sections(clinical_text)
        
        # Extract sections intelligently
        processed_text = extract_clinical_sections(clinical_text)
        
        # Get candidates
        candidates = self.retriever.get_candidates(processed_text)
        
        # LLM prediction
        prediction = self.llm_predict(processed_text, candidates)
        
        return prediction, bool(prediction)
    
    def create_qa_dataset(self, csv_path: str, output_jsonl: str, max_samples: Optional[int] = None):
        """Create QA dataset from CSV"""
        print(f"Creating dataset from: {csv_path}")
        
        df = pd.read_csv(csv_path)
        
        text_columns = [
            'Chief Complaint', 'History of Present Illness', 
            'Past Medical History', 'Physical Exam', 
            'Pertinent Results', 'Brief Hospital Course'
        ]
        
        qa_items = []
        
        for idx, row in df.iterrows():
            if max_samples and len(qa_items) >= max_samples:
                break
            
            # Parse targets from long_title column
            valid_targets = parse_long_title_descriptions(row['long_title'])
            if not valid_targets:
                continue
            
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
                "target_diagnosis": valid_targets[0] if valid_targets else ''
            }
            
            qa_items.append(qa_item)
        
        # Save dataset
        with open(output_jsonl, 'w', encoding='utf-8') as f:
            for item in qa_items:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        
        print(f"Created {len(qa_items)} QA items in {output_jsonl}")
        return qa_items
    
    def run_inference(self, input_jsonl: str, output_json: str, max_samples: Optional[int] = None, debug: bool = False):
        """Run simple inference pipeline"""
        
        print("SIMPLE LLM MEDICAL CCS INFERENCE")
        print("=" * 50)
        
        # Load data
        with open(input_jsonl, "r") as f:
            qa_items = [json.loads(line) for line in f]
        
        if max_samples:
            qa_items = qa_items[:max_samples]
        
        # Load model
        if not self.load_model():
            print("Cannot proceed without LLM model")
            return []
        
        results = []
        stats = {'exact_matches': 0, 'semantic_matches': 0, 'llm_success': 0, 'total': 0}
        
        print(f"Processing {len(qa_items)} samples...")
        t0 = time.time()
        
        for i, qa_item in enumerate(qa_items):
            try:
                prediction, llm_worked = self.predict_one(qa_item)
                
                # Evaluate
                valid_targets = qa_item.get("valid_targets", [])
                eval_result = evaluate_prediction(prediction, valid_targets)
                
                # Update stats
                stats['total'] += 1
                if llm_worked:
                    stats['llm_success'] += 1
                if eval_result.get('exact_match'):
                    stats['exact_matches'] += 1
                if eval_result.get('semantic_match'):
                    stats['semantic_matches'] += 1
                
                # Create simple result record
                result = {
                    "idx": i,
                    "subject_id": qa_item.get("subject_id"),
                    "hadm_id": qa_item.get("hadm_id"),
                    "prediction": prediction,
                    "valid_targets": valid_targets,
                    "exact_match": eval_result.get('exact_match', False),
                    "semantic_match": eval_result.get('semantic_match', False),
                    "similarity": eval_result.get('similarity', 0.0),
                    "llm_worked": llm_worked
                }
                
                results.append(result)
                
                # Debug output for first few samples
                if debug and i < 5:
                    print(f"\n--- DEBUG SAMPLE {i} ---")
                    print(f"Targets: {valid_targets[:3]}...")  # Show first 3 targets
                    print(f"Prediction: {prediction}")
                    if eval_result.get('matched_target'):
                        print(f"Best match: {eval_result['matched_target']} (sim: {eval_result['similarity']:.3f})")
                    print(f"Status: exact={eval_result.get('exact_match')}, semantic={eval_result.get('semantic_match')}")
                
                # Progress
                if (i + 1) % 50 == 0:
                    status = "✓" if eval_result.get('exact_match') else ("~" if eval_result.get('semantic_match') else "✗")
                    print(f"[{i+1:3d}/{len(qa_items):3d}] {status} {prediction[:50]}...")
                
            except Exception as e:
                print(f"Error on sample {i}: {e}")
                results.append({"idx": i, "error": str(e)})
        
        # Calculate metrics
        total = stats['total']
        exact_accuracy = stats['exact_matches'] / total if total > 0 else 0
        semantic_accuracy = stats['semantic_matches'] / total if total > 0 else 0
        llm_success_rate = stats['llm_success'] / total if total > 0 else 0
        
        # Save results
        output_data = {
            "results": results,
            "summary": {
                "total_samples": total,
                "exact_matches": stats['exact_matches'],
                "semantic_matches": stats['semantic_matches'],
                "exact_accuracy": exact_accuracy,
                "semantic_accuracy": semantic_accuracy,
                "llm_success_rate": llm_success_rate,
                "processing_time": time.time() - t0
            }
        }
        
        with open(output_json, "w") as f:
            json.dump(output_data, f, indent=2)
        
        print(f"\nRESULTS:")
        print(f"Exact matches: {stats['exact_matches']}/{total} ({exact_accuracy*100:.1f}%)")
        print(f"Semantic matches: {stats['semantic_matches']}/{total} ({semantic_accuracy*100:.1f}%)")
        print(f"LLM success: {stats['llm_success']}/{total} ({llm_success_rate*100:.1f}%)")
        print(f"Saved to: {output_json}")
        
        return results

def main():
    """Simple main function"""
    
    config = {
        'hcup_mappings': os.environ.get("HCUP_MAPPINGS", "final_hcup_mappings.csv"),
        'input_csv': os.environ.get("INPUT_CSV", "textfinal_hcup_categories_FIXED.csv"),
        'input_jsonl': "simple_qalt.jsonl",
        'output_json': "simple_resultslt.json",
        'max_samples': int(os.environ.get("MAX_SAMPLES", "500"))
    }
    
    print("SIMPLE MEDICAL CCS INFERENCE")
    print("Configuration:", config)
    
    try:
        inference = SimpleLLMInference(config['hcup_mappings'])
        
        # Create dataset
        if os.path.exists(config['input_csv']):
            inference.create_qa_dataset(
                config['input_csv'], 
                config['input_jsonl'], 
                config['max_samples']
            )
        
        # Run inference
        if os.path.exists(config['input_jsonl']):
            results = inference.run_inference(
                config['input_jsonl'],
                config['output_json'],
                config['max_samples']
            )
            return len(results) > 0
        
        return True
        
    except Exception as e:
        print(f"Error: {e}")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)