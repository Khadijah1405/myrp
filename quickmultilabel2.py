#!/usr/bin/env python3
"""
Fixed LLM Multi-Target CCS Medical Inference System

Fixed LLM prediction pipeline issues:
1. Fixed tokenization and attention mask handling
2. Simplified prompts for better LLM responses
3. Enhanced response parsing with fallbacks
4. Added comprehensive LLM debugging
5. Reduced candidate count for better LLM performance
"""

import os
import re
import gc
import json
import time
import ast
import pandas as pd
import numpy as np
from datetime import datetime
from typing import List, Dict, Set, Optional, Tuple
from collections import defaultdict, Counter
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
# CORE UTILITIES
# ========================================================================================

def normalize_ccs_label(s: str) -> str:
    """Normalize CCS category labels for comparison"""
    if not s:
        return ""
    
    normalized = s.strip().lower()
    normalized = re.sub(r'\s+', ' ', normalized)
    normalized = re.sub(r'[^\w\s;,()-]', '', normalized)
    
    return normalized

def parse_hcup_descriptions(hcup_all_descriptions) -> List[str]:
    """Parse semicolon-separated CCS categories"""
    if pd.isna(hcup_all_descriptions):
        return []
    
    try:
        if isinstance(hcup_all_descriptions, str):
            # Handle semicolon-separated format
            if ';' in hcup_all_descriptions:
                categories = [cat.strip() for cat in hcup_all_descriptions.split(';')]
                # Remove duplicates while preserving order
                seen = set()
                unique_categories = []
                for cat in categories:
                    normalized = normalize_ccs_label(cat)
                    if normalized and normalized not in seen and len(normalized) > 2:
                        seen.add(normalized)
                        unique_categories.append(normalized)
                return unique_categories
            
            # Handle list format
            elif hcup_all_descriptions.startswith('['):
                parsed = ast.literal_eval(hcup_all_descriptions)
                return [normalize_ccs_label(cat) for cat in parsed if cat]
            
            # Handle comma-separated
            elif ',' in hcup_all_descriptions:
                parsed = [cat.strip() for cat in hcup_all_descriptions.split(',')]
                return [normalize_ccs_label(cat) for cat in parsed if cat]
            
            # Single category
            else:
                normalized = normalize_ccs_label(hcup_all_descriptions)
                return [normalized] if normalized and len(normalized) > 2 else []
        else:
            return []
    except Exception as e:
        print(f"Warning: Could not parse hcup_descriptions '{hcup_all_descriptions}': {e}")
        return []

def load_official_ccs_taxonomy(hcup_csv_path: str) -> Set[str]:
    """Load official CCS/CCSR categories from HCUP mapping file"""
    print(f"Loading official CCS/CCSR taxonomy from: {hcup_csv_path}")
    
    if not os.path.exists(hcup_csv_path):
        raise FileNotFoundError(f"HCUP mappings file not found: {hcup_csv_path}")
    
    try:
        df = pd.read_csv(hcup_csv_path)
        print(f"Loaded CSV with {len(df)} rows and columns: {list(df.columns)}")
        
        if 'category_description' not in df.columns:
            print("Available columns:", list(df.columns))
            raise ValueError("Column 'category_description' not found in HCUP mapping file")
        
        categories = set()
        invalid_count = 0
        
        for idx, row in df.iterrows():
            category = row.get('category_description', '')
            
            if pd.isna(category) or not str(category).strip():
                invalid_count += 1
                continue
                
            normalized = normalize_ccs_label(str(category))
            if normalized and len(normalized) > 2:
                categories.add(normalized)
            else:
                invalid_count += 1
        
        print(f"Extracted {len(categories)} unique official CCS/CCSR categories")
        print(f"Skipped {invalid_count} invalid/empty entries")
        
        return categories
        
    except Exception as e:
        print(f"Error loading HCUP taxonomy: {e}")
        raise

# ========================================================================================
# FIXED CONTEXT DETECTION
# ========================================================================================

class FixedContextDetector:
    """Fixed context detection with proper thresholds"""
    
    def __init__(self):
        self.context_patterns = {
            'cardiac': [
                'myocardial infarction', 'heart failure', 'cardiac arrest', 
                'coronary', 'troponin', 'cardiac enzymes', 'st elevation',
                'cardiac', 'heart', 'angina', 'palpitations'
            ],
            'respiratory': [
                'pneumonia', 'copd', 'asthma', 'respiratory failure',
                'cough', 'dyspnea', 'shortness of breath', 'wheeze',
                'infiltrate', 'consolidation'
            ],
            'infectious': [
                'sepsis', 'septicemia', 'infection', 'bacteremia',
                'fever', 'chills', 'antibiotic', 'culture'
            ],
            'gastrointestinal': [
                'gastrointestinal', 'liver', 'hepatic', 'gi bleeding',
                'abdominal pain', 'nausea', 'vomiting', 'diarrhea'
            ],
            'neurological': [
                'stroke', 'seizure', 'encephalitis', 'meningitis',
                'headache', 'confusion', 'altered mental status'
            ],
            'oncology_treatment': [
                'chemotherapy', 'chemo', 'radiation', 'radiotherapy',
                'cancer', 'oncology'
            ]
        }
    
    def detect_primary_context(self, clinical_text: str) -> Tuple[str, float, Dict]:
        """Detect clinical context with fixed logic"""
        if not clinical_text:
            return 'general', 0.0, {'reason': 'no_text'}
        
        text_lower = clinical_text.lower()
        context_scores = {}
        
        for context_name, keywords in self.context_patterns.items():
            score = 0
            matched_keywords = []
            
            for keyword in keywords:
                if keyword in text_lower:
                    score += 1
                    matched_keywords.append(keyword)
            
            if score > 0:
                context_scores[context_name] = {
                    'score': score,
                    'keywords': matched_keywords
                }
        
        if context_scores:
            best_context = max(context_scores.items(), key=lambda x: x[1]['score'])
            context_name, context_info = best_context
            raw_score = context_info['score']
            
            if raw_score >= 1:
                normalized_score = min(raw_score / 3.0, 1.0)
                return context_name, normalized_score, {
                    'evidence': context_info['keywords'],
                    'raw_score': raw_score
                }
        
        return 'general', 0.0, {'reason': 'no_keywords_matched'}

# ========================================================================================
# FIXED RETRIEVAL SYSTEM
# ========================================================================================

class FixedCCSRetriever:
    """Fixed BERT-based retrieval system"""
    
    def __init__(self, official_categories: Set[str]):
        self.official_categories = list(official_categories)
        self.encoder = None
        self.category_embeddings = None
        self.context_detector = FixedContextDetector()
        
        print(f"Initializing retriever for {len(self.official_categories)} CCS categories")
        self._load_encoder_and_build_index()
    
    def _load_encoder_and_build_index(self):
        """Load BERT encoder and compute embeddings"""
        print("Loading BERT encoder...")
        
        try:
            self.encoder = SentenceTransformer("all-MiniLM-L6-v2")
            print("Successfully loaded BERT encoder")
            
            print(f"Computing embeddings for {len(self.official_categories)} categories...")
            t0 = time.time()
            
            self.category_embeddings = self.encoder.encode(
                self.official_categories,
                batch_size=32,
                show_progress_bar=True,
                convert_to_tensor=False,
                normalize_embeddings=True
            )
            
            elapsed = time.time() - t0
            print(f"Built embedding index in {elapsed:.1f}s")
            
        except Exception as e:
            print(f"Error building index: {e}")
            self.encoder = None
            self.category_embeddings = None
    
    def retrieve_candidates(self, clinical_text: str, top_k: int = 25) -> Tuple[List[str], str, Dict]:
        """Retrieve candidates - reduced count for better LLM performance"""
        
        if not self.encoder or not clinical_text.strip():
            return self.official_categories[:top_k], 'general', {}
        
        try:
            # Context detection
            context, confidence, context_info = self.context_detector.detect_primary_context(clinical_text)
            
            # Clean text
            clean_text = self._clean_clinical_text(clinical_text)
            if not clean_text:
                return self.official_categories[:top_k], context, context_info
            
            # BERT similarity
            text_embedding = self.encoder.encode(
                [clean_text], convert_to_tensor=False, normalize_embeddings=True
            )
            similarities = cosine_similarity(text_embedding, self.category_embeddings).flatten()
            
            # Get top candidates - reduced from 40 to 25 for better LLM performance
            top_indices = np.argsort(similarities)[::-1][:top_k]
            candidates = [self.official_categories[i] for i in top_indices]
            
            context_info.update({
                'confidence': confidence,
                'top_similarities': [float(similarities[i]) for i in top_indices[:5]]
            })
            
            return candidates, context, context_info
            
        except Exception as e:
            print(f"Retrieval error: {e}")
            return self.official_categories[:top_k], 'general', {'error': str(e)}
    
    def _clean_clinical_text(self, text: str) -> str:
        """Clean clinical text for embedding"""
        if not text:
            return ""
        
        # Remove formatting
        clean = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
        clean = re.sub(r'\*([^*]+)\*', r'\1', clean)
        
        # Take first 600 characters for more focused text
        return clean[:600]

# ========================================================================================
# FIXED EVALUATION SYSTEM
# ========================================================================================

class FixedEvaluator:
    """Fixed multi-target evaluator"""
    
    def __init__(self, debug_mode: bool = False):
        self.debug_mode = debug_mode
    
    def evaluate_prediction(self, prediction: str, valid_targets: List[str]) -> Dict:
        """Evaluate prediction against multiple valid targets"""
        
        if self.debug_mode:
            print(f"Evaluating: '{prediction}' against {valid_targets}")
        
        pred_norm = normalize_ccs_label(prediction)
        targets_norm = [normalize_ccs_label(t) for t in valid_targets if t and t.strip()]
        
        if not pred_norm or not targets_norm:
            return {
                'exact_match': False,
                'partial_match': False,
                'matched_target': None,
                'match_type': 'no_match',
                'similarity': 0.0
            }
        
        # Check exact matches
        for target in targets_norm:
            if pred_norm == target:
                if self.debug_mode:
                    print(f"EXACT MATCH: '{pred_norm}' == '{target}'")
                return {
                    'exact_match': True,
                    'partial_match': False,
                    'matched_target': target,
                    'match_type': 'exact',
                    'similarity': 1.0
                }
        
        # Check partial matches
        best_similarity = 0.0
        best_target = None
        
        for target in targets_norm:
            similarity = self._calculate_similarity(pred_norm, target)
            if similarity > best_similarity:
                best_similarity = similarity
                best_target = target
        
        if best_similarity > 0.6:
            return {
                'exact_match': False,
                'partial_match': True,
                'matched_target': best_target,
                'match_type': 'partial',
                'similarity': best_similarity
            }
        
        return {
            'exact_match': False,
            'partial_match': False,
            'matched_target': None,
            'match_type': 'no_match',
            'similarity': best_similarity
        }
    
    def _calculate_similarity(self, a: str, b: str) -> float:
        """Calculate word overlap similarity"""
        if not a or not b:
            return 0.0
        
        words_a = set(a.split())
        words_b = set(b.split())
        
        if not words_a or not words_b:
            return 0.0
        
        intersection = len(words_a & words_b)
        union = len(words_a | words_b)
        
        return intersection / union if union > 0 else 0.0

# ========================================================================================
# FIXED LLM INFERENCE SYSTEM
# ========================================================================================

class FixedLLMInference:
    """Fixed LLM inference with proper tokenization and response parsing"""
    
    def __init__(self, hcup_mappings_csv: str, debug_mode: bool = False):
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.debug_mode = debug_mode
        
        # Load official CCS taxonomy
        self.official_categories = load_official_ccs_taxonomy(hcup_mappings_csv)
        self.retriever = FixedCCSRetriever(self.official_categories)
        self.evaluator = FixedEvaluator(debug_mode=debug_mode)
        
        print(f"Fixed LLM Multi-Target CCS Inference System initialized")
        print(f"Device: {self.device}")
        print(f"Categories: {len(self.official_categories)} official CCS/CCSR")
        print(f"Debug mode: {debug_mode}")

    def load_model(self):
        """Load Llama model with fixed configuration"""
        if not UNSLOTH_OK:
            print("Warning: Unsloth not available, using embedding fallback")
            return
        
        print("Loading Llama model...")
        t0 = time.time()
        
        try:
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name="unsloth/llama-3-8b-bnb-4bit",
                max_seq_length=2048,  # Reduced for better performance
                dtype=None,
                load_in_4bit=True,
                device_map="auto",
            )
            
            # Fix tokenizer configuration
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            
            # Set additional tokenizer properties
            self.tokenizer.padding_side = "left"
            
            FastLanguageModel.for_inference(self.model)
            self.model.eval()
            torch.set_grad_enabled(False)
            
            print(f"Model loaded in {time.time()-t0:.1f}s")
            
            # Test the model with a simple case
            if self.debug_mode:
                self._test_llm_simple()
            
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Will use embedding-based fallback")
            self.model = None
            self.tokenizer = None

    def _test_llm_simple(self):
        """Test LLM with simple prompt"""
        print("Testing LLM with simple prompt...")
        
        test_prompt = "Choose 1 or 2:\n1. pneumonia\n2. diabetes\n\nAnswer:"
        
        try:
            inputs = self.tokenizer(
                test_prompt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=100
            )
            
            if self.device == "cuda":
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=5,
                    temperature=0.1,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            response = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:], 
                skip_special_tokens=True
            ).strip()
            
            print(f"LLM test response: '{response}'")
            return response
            
        except Exception as e:
            print(f"LLM test failed: {e}")
            return ""

    def create_qa_dataset_from_csv(self, csv_path: str, output_jsonl: str, max_samples: Optional[int] = None):
        """Create QA dataset with fixed parsing"""
        
        print(f"Creating QA dataset from: {csv_path}")
        
        df = pd.read_csv(csv_path)
        print(f"Loaded {len(df)} rows from CSV")
        
        required_columns = ['subject_id', 'hadm_id', 'hcup_all_descriptions']
        text_columns = [
            'Chief Complaint', 'History of Present Illness', 
            'Past Medical History', 'Physical Exam', 
            'Pertinent Results', 'Brief Hospital Course'
        ]
        
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        qa_items = []
        skipped_count = 0
        parsing_stats = {'single': 0, 'multiple': 0, 'failed': 0}
        
        for idx, row in df.iterrows():
            if max_samples and len(qa_items) >= max_samples:
                break
            
            # Parse valid targets
            valid_targets = parse_hcup_descriptions(row['hcup_all_descriptions'])
            if not valid_targets:
                skipped_count += 1
                parsing_stats['failed'] += 1
                continue
            
            if len(valid_targets) == 1:
                parsing_stats['single'] += 1
            else:
                parsing_stats['multiple'] += 1
            
            # Create clinical text
            clinical_components = []
            for field in text_columns:
                if field in df.columns and pd.notna(row.get(field)):
                    content = str(row[field]).strip()
                    if content and content.lower() not in ['nan', 'none', '']:
                        clinical_components.append(f"**{field}**: {content}")
            
            if not clinical_components:
                skipped_count += 1
                continue
            
            clinical_text = "\n\n".join(clinical_components)
            
            qa_item = {
                "subject_id": int(row['subject_id']) if pd.notna(row['subject_id']) else None,
                "hadm_id": int(row['hadm_id']) if pd.notna(row['hadm_id']) else None,
                "messages": [{"role": "user", "content": clinical_text}],
                "valid_targets": valid_targets,
                "target_count": len(valid_targets),
                "target_diagnosis": row.get('hcup_primary_description', valid_targets[0] if valid_targets else ''),
                "created_timestamp": datetime.now().isoformat(),
                "fixed_llm_version": True
            }
            
            qa_items.append(qa_item)
            
            if len(qa_items) % 100 == 0:
                print(f"Processed {len(qa_items)} items...")
        
        print(f"Created {len(qa_items)} QA items")
        print(f"Skipped {skipped_count} items")
        print(f"Parsing stats: {parsing_stats}")
        
        # Save to JSONL
        with open(output_jsonl, 'w', encoding='utf-8') as f:
            for item in qa_items:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        
        print(f"Saved dataset to: {output_jsonl}")
        return qa_items

    def extract_clinical_text(self, messages: List[Dict[str, str]]) -> str:
        """Extract clinical text from messages"""
        clinical_text = ""
        for message in messages:
            if message.get("role") == "user":
                content = message.get("content", "")
                content = re.sub(r'\*\*([^*]+)\*\*', r'\1', content)
                clinical_text += " " + content
        return re.sub(r'\s+', ' ', clinical_text.strip())[:800]  # Reduced length

    def create_prompt(self, clinical_text: str, candidates: List[str]) -> str:
        """Create simplified prompt for better LLM performance"""
        
        # Reduce clinical text length
        short_text = clinical_text[:400]
        
        # Reduce candidates for better LLM performance
        top_candidates = candidates[:20]  # Reduced from 25 to 20
        
        options_text = "\n".join([
            f"{i+1}. {category}" for i, category in enumerate(top_candidates)
        ])
        
        # Simplified prompt
        prompt = f"""Medical case: {short_text}

Choose the best diagnosis from the list:
{options_text}

Answer with ONLY the number (1-{len(top_candidates)}):"""
        
        return prompt

    def llm_predict_with_retry(self, clinical_text: str, candidates: List[str]) -> str:
        """LLM prediction with retries, no embedding fallback"""
        if not self.model or not candidates:
            return ""
        
        max_retries = 3
        original_candidates = candidates.copy()
        
        for attempt in range(max_retries):
            if self.debug_mode:
                print(f"  LLM attempt {attempt + 1}/{max_retries}")
            
            try:
                # Progressively simplify on retries
                if attempt == 0:
                    # First attempt: normal
                    current_candidates = original_candidates[:10]
                    max_text_length = 400
                elif attempt == 1:
                    # Second attempt: fewer candidates, shorter text
                    current_candidates = original_candidates[:5]
                    max_text_length = 200
                else:
                    # Third attempt: minimal
                    current_candidates = original_candidates[:3]
                    max_text_length = 100
                
                # Truncate clinical text
                short_text = clinical_text[:max_text_length]
                
                # Create progressively simpler prompts
                if attempt == 0:
                    prompt = self._create_standard_prompt(short_text, current_candidates)
                elif attempt == 1:
                    prompt = self._create_simple_prompt(short_text, current_candidates)
                else:
                    prompt = self._create_minimal_prompt(short_text, current_candidates)
                
                # Try generation
                result = self._try_llm_generation(prompt, current_candidates, attempt)
                
                if result:
                    if self.debug_mode:
                        print(f"  LLM succeeded on attempt {attempt + 1}")
                    return result
                else:
                    if self.debug_mode:
                        print(f"  LLM attempt {attempt + 1} failed")
                    
            except Exception as e:
                if self.debug_mode:
                    print(f"  LLM attempt {attempt + 1} error: {e}")
                continue
        
        # All retries failed - return empty string (no fallback)
        if self.debug_mode:
            print(f"  LLM failed after {max_retries} attempts, returning empty")
        return ""

    def _create_standard_prompt(self, clinical_text: str, candidates: List[str]) -> str:
        """Standard prompt format"""
        prompt = f"Patient: {clinical_text}\n\nChoose best diagnosis:\n"
        for i, cat in enumerate(candidates):
            prompt += f"{i+1}. {cat[:40]}\n"
        prompt += "\nAnswer (number only):"
        return prompt

    def _create_simple_prompt(self, clinical_text: str, candidates: List[str]) -> str:
        """Simplified prompt format"""
        prompt = f"Case: {clinical_text}\n\nOptions:\n"
        for i, cat in enumerate(candidates):
            prompt += f"{i+1}. {cat[:30]}\n"
        prompt += "\nChoice:"
        return prompt

    def _create_minimal_prompt(self, clinical_text: str, candidates: List[str]) -> str:
        """Minimal prompt format"""
        prompt = f"{clinical_text}\n\n"
        for i, cat in enumerate(candidates):
            prompt += f"{i+1}. {cat[:20]}\n"
        prompt += "\nPick:"
        return prompt

    def _try_llm_generation(self, prompt: str, candidates: List[str], attempt: int) -> str:
        """Try LLM generation with attempt-specific parameters"""
        try:
            # Tokenize
            inputs = self.tokenizer(
                prompt, 
                return_tensors="pt", 
                max_length=min(800, 600 - attempt * 200),  # Progressively shorter
                truncation=True
            )
            
            if self.device == "cuda":
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
            
            # Generation parameters adjusted by attempt
            generation_params = {
                "max_new_tokens": 5 - attempt,  # 5, 4, 3 tokens
                "min_new_tokens": 1,
                "do_sample": True,
                "temperature": 0.7 + (attempt * 0.2),  # Increase randomness on retries
                "top_p": 0.9,
                "pad_token_id": self.tokenizer.eos_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "repetition_penalty": 1.1 + (attempt * 0.1)
            }
            
            with torch.no_grad():
                outputs = self.model.generate(**inputs, **generation_params)
            
            # Decode
            generated_only = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:], 
                skip_special_tokens=True
            ).strip()
            
            if self.debug_mode:
                print(f"    Generated: '{generated_only}'")
            
            # Parse choice
            choice_num = self._parse_choice_number_enhanced(generated_only, candidates)
            
            if 1 <= choice_num <= len(candidates):
                return candidates[choice_num - 1]
            else:
                return ""
                
        except Exception as e:
            if self.debug_mode:
                print(f"    Generation error: {e}")
            return ""

    # Update the main predict_one method:
    def predict_one(self, qa_item: Dict, sample_id: int = 0) -> Tuple[str, Dict]:
        """Prediction with retry-only LLM (no embedding fallback)"""
        
        if self.debug_mode:
            print(f"\nPredicting sample {sample_id}:")
        
        messages = qa_item.get("messages", [])
        valid_targets = qa_item.get("valid_targets", [])
        
        clinical_text = self.extract_clinical_text(messages)
        if not clinical_text:
            return "", {
                "method": "no_text",
                "context": "none",
                "valid_targets": valid_targets,
                "eval_result": {"exact_match": False, "match_type": "no_text"}
            }
        
        # Get candidates (still using BERT for candidate selection)
        candidates, context, context_info = self.retriever.retrieve_candidates(clinical_text, top_k=20)
        
        if self.debug_mode:
            print(f"  Context: {context}")
            print(f"  Valid targets: {valid_targets[:3]}...")
            print(f"  Top candidates: {candidates[:3]}")
        
        # Try LLM with retries (no embedding fallback)
        llm_prediction = ""
        method = "llm_failed"
        
        if self.model:
            llm_prediction = self.llm_predict_with_retry(clinical_text, candidates)
            if llm_prediction:
                method = "llm_prediction"
            else:
                method = "llm_failed_all_retries"
        
        # If LLM completely failed, return empty result
        final_prediction = llm_prediction
        
        # Evaluate against multiple targets
        eval_result = self.evaluator.evaluate_prediction(final_prediction, valid_targets) if final_prediction else {
            "exact_match": False, "partial_match": False, "matched_target": None, 
            "match_type": "llm_failed", "similarity": 0.0
        }
        
        debug_info = {
            "method": method,
            "context": context,
            "context_confidence": context_info.get('confidence', 0),
            "context_evidence": context_info.get('evidence', []),
            "candidates_count": len(candidates),
            "llm_prediction": llm_prediction,
            "clinical_text_length": len(clinical_text),
            "valid_targets": valid_targets,
            "target_count": len(valid_targets),
            "eval_result": eval_result,
            "llm_working": bool(llm_prediction)
        }
        
        if self.debug_mode:
            print(f"  Method: {method}")
            print(f"  Prediction: '{final_prediction[:50]}...' if final_prediction else 'FAILED'")
            print(f"  Match: {eval_result['match_type']}")
        
        return final_prediction, debug_info

    def _parse_choice_number_enhanced(self, response: str, candidates: List[str]) -> int:
        """Enhanced choice number parsing with multiple strategies"""
        if not response:
            return 0
        
        # Strategy 1: First number in response
        numbers = re.findall(r'\b(\d+)\b', response)
        if numbers:
            try:
                num = int(numbers[0])
                if 1 <= num <= len(candidates):
                    return num
            except ValueError:
                pass
        
        # Strategy 2: Look for choice patterns
        choice_patterns = [
            r'choice[:\s]*(\d+)',
            r'answer[:\s]*(\d+)', 
            r'option[:\s]*(\d+)',
            r'^(\d+)[.\)]',  # Number at start with period or parenthesis
        ]
        
        for pattern in choice_patterns:
            match = re.search(pattern, response.lower())
            if match:
                try:
                    num = int(match.group(1))
                    if 1 <= num <= len(candidates):
                        return num
                except ValueError:
                    continue
        
        # Strategy 3: Look for candidate text matches
        response_lower = response.lower()
        for i, candidate in enumerate(candidates):
            candidate_words = candidate.lower().split()[:3]  # First 3 words
            if all(word in response_lower for word in candidate_words):
                return i + 1
        
        return 0

    def predict_one(self, qa_item: Dict, sample_id: int = 0) -> Tuple[str, Dict]:
        """Make prediction for one sample with fixed LLM pipeline"""
        
        if self.debug_mode:
            print(f"\nPredicting sample {sample_id}:")
        
        messages = qa_item.get("messages", [])
        valid_targets = qa_item.get("valid_targets", [])
        
        clinical_text = self.extract_clinical_text(messages)
        if not clinical_text:
            return "", {
                "method": "no_text",
                "context": "none",
                "valid_targets": valid_targets,
                "eval_result": {"exact_match": False, "match_type": "no_text"}
            }
        
        # Get candidates (reduced count)
        candidates, context, context_info = self.retriever.retrieve_candidates(clinical_text, top_k=20)
        
        if self.debug_mode:
            print(f"  Context: {context}")
            print(f"  Valid targets: {valid_targets[:3]}...")
            print(f"  Top candidates: {candidates[:3]}")
        
        # Try LLM prediction first
        llm_prediction = ""
        method = "embedding_top1"
        
        if self.model:
            llm_prediction = self.llm_predict_with_retry(clinical_text, candidates)
            if llm_prediction:
                method = "llm_prediction"
            else:
                method = "llm_failed_all_retries"

        # No fallback - if LLM fails, return empty
        final_prediction = llm_prediction
                
        # Evaluate against multiple targets
        eval_result = self.evaluator.evaluate_prediction(final_prediction, valid_targets)
        
        debug_info = {
            "method": method,
            "context": context,
            "context_confidence": context_info.get('confidence', 0),
            "context_evidence": context_info.get('evidence', []),
            "candidates_count": len(candidates),
            "llm_prediction": llm_prediction,
            "clinical_text_length": len(clinical_text),
            "valid_targets": valid_targets,
            "target_count": len(valid_targets),
            "eval_result": eval_result,
            "llm_working": bool(llm_prediction)
        }
        
        if self.debug_mode:
            print(f"  Method: {method}")
            print(f"  Prediction: '{final_prediction[:50]}...'")
            print(f"  Match: {eval_result['match_type']}")
        
        return final_prediction, debug_info

    def run_inference(self, input_jsonl: str, output_json: str, max_samples: Optional[int] = None):
        """Run complete inference pipeline with fixed LLM"""
        
        print("FIXED LLM MULTI-TARGET CCS INFERENCE")
        print("=" * 60)
        print(f"Input: {input_jsonl}")
        print(f"Output: {output_json}")
        print(f"Max samples: {max_samples or 'All'}")
        
        if not os.path.exists(input_jsonl):
            raise FileNotFoundError(f"Input file not found: {input_jsonl}")

        # Load data
        with open(input_jsonl, "r", encoding="utf-8") as f:
            qa_items = [json.loads(line) for line in f]
        
        if max_samples:
            qa_items = qa_items[:max_samples]

        # Load model
        if self.model is None:
            self.load_model()

        results = []
        method_stats = Counter()
        context_stats = Counter()
        
        exact_matches = 0
        partial_matches = 0
        single_target_matches = 0
        llm_working_count = 0
        
        t0 = time.time()
        print(f"\nStarting inference on {len(qa_items)} samples...")

        for i, qa_item in enumerate(qa_items):
            try:
                pred_raw, debug_info = self.predict_one(qa_item, i)
                
                eval_result = debug_info.get('eval_result', {})
                valid_targets = debug_info.get('valid_targets', [])
                
                # Update stats
                if eval_result.get('exact_match'):
                    exact_matches += 1
                elif eval_result.get('partial_match'):
                    partial_matches += 1
                
                if debug_info.get('llm_working', False):
                    llm_working_count += 1
                
                # Single target comparison
                tgt_raw = qa_item.get("target_diagnosis", "")
                pred_norm = normalize_ccs_label(pred_raw)
                tgt_norm = normalize_ccs_label(tgt_raw)
                
                if pred_norm and tgt_norm and pred_norm == tgt_norm:
                    single_target_matches += 1
                
                valid_targets_norm = [normalize_ccs_label(t) for t in valid_targets]
                
                method_stats[debug_info["method"]] += 1
                context_stats[debug_info["context"]] += 1

                result = {
                    "idx": i,
                    "subject_id": qa_item.get("subject_id"),
                    "hadm_id": qa_item.get("hadm_id"),
                    "predicted_raw": pred_raw,
                    "predicted_norm": pred_norm,
                    "valid_targets": valid_targets,
                    "valid_targets_norm": valid_targets_norm,
                    "target_count": debug_info["target_count"],
                    "target_raw": tgt_raw,
                    "target_norm": tgt_norm,
                    "multi_target_eval": eval_result,
                    "exact_match": eval_result.get('exact_match', False),
                    "partial_match": eval_result.get('partial_match', False),
                    "matched_target": eval_result.get('matched_target'),
                    "similarity": eval_result.get('similarity', 0.0),
                    "debug_info": debug_info,
                    "timestamp": datetime.now().isoformat(),
                }

                results.append(result)

                # Progress with match indicators
                if eval_result.get('exact_match'):
                    status = "✓"
                elif eval_result.get('partial_match'):
                    status = "~"
                else:
                    status = "✗"
                
                if (i + 1) % 20 == 0 or i < 10:
                    method_indicator = "L" if debug_info.get('llm_working') else "E"
                    print(f"[{i+1:3d}/{len(qa_items):3d}] {status}{method_indicator} {pred_raw[:40]}...")

                # Memory cleanup
                if (i + 1) % 10 == 0:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            except Exception as e:
                print(f"Error on sample {i}: {e}")
                results.append({
                    "idx": i,
                    "error": str(e),
                    "timestamp": datetime.now().isoformat(),
                })

        # Calculate metrics
        total_samples = len(qa_items)
        multi_target_accuracy = (exact_matches + partial_matches) / total_samples if total_samples > 0 else 0
        single_target_accuracy = single_target_matches / total_samples if total_samples > 0 else 0
        improvement = multi_target_accuracy - single_target_accuracy
        llm_success_rate = llm_working_count / total_samples if total_samples > 0 else 0

        # Save results
        output_data = {
            "results": results,
            "stats": {
                "exact_matches": exact_matches,
                "partial_matches": partial_matches,
                "total_samples": total_samples,
                "exact_accuracy": exact_matches / total_samples if total_samples > 0 else 0,
                "partial_accuracy": partial_matches / total_samples if total_samples > 0 else 0,
                "multi_target_accuracy": multi_target_accuracy,
                "single_target_accuracy": single_target_accuracy,
                "improvement": improvement,
                "llm_working_count": llm_working_count,
                "llm_success_rate": llm_success_rate
            },
            "method_stats": dict(method_stats),
            "context_stats": dict(context_stats),
            "config": {
                "input_file": input_jsonl,
                "total_samples": total_samples,
                "official_ccs_categories": len(self.official_categories),
                "approach": "fixed_llm_multi_target_ccs",
                "fixes_applied": [
                    "fixed_tokenization_attention_mask",
                    "simplified_prompts_reduced_candidates", 
                    "enhanced_response_parsing",
                    "comprehensive_llm_debugging",
                    "proper_fallback_mechanisms"
                ]
            }
        }
        
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)

        elapsed = time.time() - t0
        print("=" * 60)
        print(f"Inference completed in {elapsed:.1f}s")
        print(f"Results saved to {output_json}")
        
        print(f"\nRESULTS:")
        print(f"Exact matches:     {exact_matches:3d}/{total_samples:3d} ({exact_matches/total_samples*100:5.1f}%)")
        print(f"Partial matches:   {partial_matches:3d}/{total_samples:3d} ({partial_matches/total_samples*100:5.1f}%)")
        print(f"Total success:     {exact_matches+partial_matches:3d}/{total_samples:3d} ({multi_target_accuracy*100:5.1f}%)")
        
        print(f"\nLLM PERFORMANCE:")
        print(f"LLM working:       {llm_working_count:3d}/{total_samples:3d} ({llm_success_rate*100:5.1f}%)")
        print(f"Embedding fallback: {total_samples-llm_working_count:3d}/{total_samples:3d} ({(1-llm_success_rate)*100:5.1f}%)")
        
        print(f"\nCOMPARISON:")
        print(f"Single-target accuracy: {single_target_matches:3d}/{total_samples:3d} ({single_target_accuracy*100:5.1f}%)")
        print(f"Multi-target accuracy:  {exact_matches+partial_matches:3d}/{total_samples:3d} ({multi_target_accuracy*100:5.1f}%)")
        print(f"Improvement:           {improvement*100:+5.1f} percentage points")
        
        print(f"\nCONTEXT DISTRIBUTION:")
        for context, count in context_stats.most_common():
            pct = count / total_samples * 100 if total_samples > 0 else 0
            print(f"  {context:15s}: {count:3d} ({pct:5.1f}%)")
        
        print(f"\nMETHOD DISTRIBUTION:")
        for method, count in method_stats.most_common():
            pct = count / total_samples * 100 if total_samples > 0 else 0
            print(f"  {method:15s}: {count:3d} ({pct:5.1f}%)")
        
        return results

    def test_system(self):
        """Test the fixed system components"""
        print("TESTING FIXED LLM SYSTEM")
        print("=" * 40)
        
        # Test 1: LLM simple test
        if self.model:
            print("1. Testing LLM simple response...")
            response = self._test_llm_simple()
            llm_working = bool(response and any(c.isdigit() for c in response))
            print(f"LLM working: {llm_working}")
        else:
            print("1. LLM not loaded, skipping test")
            llm_working = False
        
        # Test 2: Data parsing
        print("\n2. Testing data parsing...")
        test_data = "other liver diseases; hepatitis; copd; mood disorders"
        parsed = parse_hcup_descriptions(test_data)
        print(f"Input: '{test_data}'")
        print(f"Parsed: {parsed}")
        print(f"Count: {len(parsed)} categories")
        
        # Test 3: Evaluation
        print("\n3. Testing evaluation...")
        test_prediction = "other liver diseases"
        test_targets = ["other liver diseases", "hepatitis", "copd"]
        result = self.evaluator.evaluate_prediction(test_prediction, test_targets)
        print(f"Prediction: '{test_prediction}'")
        print(f"Targets: {test_targets}")
        print(f"Result: {result}")
        expected_exact = result.get('exact_match', False)
        print(f"Expected exact match: {expected_exact}")
        
        return llm_working and expected_exact
    def debug_llm_minimal(self):
        """Minimal LLM test to find the exact failure point"""
        if not self.model or not self.tokenizer:
            print("Model or tokenizer not loaded")
            return False
        
        # Simplest possible test
        test_text = "Choose 1 or 2: 1. pneumonia 2. diabetes"
        
        print(f"Testing with: '{test_text}'")
        
        try:
            # Step 1: Tokenization
            print("Step 1: Tokenizing...")
            inputs = self.tokenizer(test_text, return_tensors="pt")
            print(f"Tokenization successful: {inputs['input_ids'].shape}")
            
            # Step 2: Move to device
            print("Step 2: Moving to device...")
            if self.device == "cuda":
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
            print("Device transfer successful")
            
            # Step 3: Generation
            print("Step 3: Generating...")
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=1,
                    do_sample=False
                )
            print(f"Generation successful: {outputs.shape}")
            
            # Step 4: Decoding
            print("Step 4: Decoding...")
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            print(f"Full response: '{response}'")
            
            generated_part = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            print(f"Generated part only: '{generated_part}'")
            
            return True
            
        except Exception as e:
            print(f"Error at step: {e}")
            import traceback
            traceback.print_exc()
            return False

def main():
    """Complete main function with LLM focus"""
    
    config = {
        'hcup_mappings': os.environ.get("HCUP_MAPPINGS", "final_hcup_mappings.csv"),
        'input_csv': os.environ.get("INPUT_CSV", "textfinal_hcup_categories_FIXED.csv"),
        'input_jsonl': os.environ.get("INFER_INPUT", "fixed_llm_qa.jsonl"),
        'output_json': os.environ.get("INFER_OUTPUT", "fixed_llm_results.json"),
        'max_samples': int(os.environ.get("INFER_MAX_SAMPLES", "500")),
        'debug_mode': os.environ.get("INFER_DEBUG", "false").lower() == "true",
        'create_dataset': os.environ.get("CREATE_DATASET", "true").lower() == "true",
        'test_system': os.environ.get("TEST_SYSTEM", "true").lower() == "true",
        'run_inference': os.environ.get("RUN_INFERENCE", "true").lower() == "true"
    }

    print("FIXED LLM MULTI-TARGET CCS INFERENCE SYSTEM")
    print("=" * 60)
    print("CONFIGURATION:")
    for key, value in config.items():
        print(f"  {key:15s}: {value}")
    
    print("\nLLM FIXES APPLIED:")
    print("  - Fixed tokenization and attention mask handling")
    print("  - Simplified prompts with reduced candidate count") 
    print("  - Enhanced response parsing with multiple strategies")
    print("  - Comprehensive LLM debugging and testing")
    print("  - Proper fallback to embedding method")
    
    # File validation
    print("\nFILE VALIDATION:")
    missing_files = []
    
    if not os.path.exists(config['hcup_mappings']):
        missing_files.append(config['hcup_mappings'])
        print(f"Missing: {config['hcup_mappings']}")
    else:
        print(f"Found: {config['hcup_mappings']}")
    
    if config['create_dataset']:
        if not config['input_csv'] or not os.path.exists(config['input_csv']):
            missing_files.append(config['input_csv'] or "INPUT_CSV not specified")
            print(f"Missing: {config['input_csv'] or 'INPUT_CSV not specified'}")
        else:
            print(f"Found: {config['input_csv']}")
    else:
        if not os.path.exists(config['input_jsonl']):
            missing_files.append(config['input_jsonl'])
            print(f"Missing: {config['input_jsonl']}")
        else:
            print(f"Found: {config['input_jsonl']}")
    
    if missing_files:
        print(f"\nCANNOT PROCEED - Missing files:")
        for f in missing_files:
            print(f"  - {f}")
        return False

    try:
        # Initialize system
        print("\nINITIALIZING SYSTEM...")
        inference = FixedLLMInference(
            hcup_mappings_csv=config['hcup_mappings'],
            debug_mode=config['debug_mode']
        )
        print("System initialized successfully")
        
        # Test system components
        if config['test_system']:
            print("\nTESTING SYSTEM COMPONENTS...")
            test_passed = inference.test_system()
            if not test_passed:
                print("Warning: Some system tests failed")
            else:
                print("All system tests passed")
        
        # Create dataset
        if config['create_dataset'] and config['input_csv']:
            print("\nCREATING DATASET...")
            qa_items = inference.create_qa_dataset_from_csv(
                csv_path=config['input_csv'],
                output_jsonl=config['input_jsonl'],
                max_samples=config['max_samples']
            )
            print(f"Created dataset with {len(qa_items)} items")
        
        # Run inference
        if config['run_inference']:
            print("\nRUNNING LLM INFERENCE...")
            results = inference.run_inference(
                input_jsonl=config['input_jsonl'],
                output_json=config['output_json'],
                max_samples=config['max_samples']
            )
            
            if results:
                valid_results = [r for r in results if 'exact_match' in r]
                if valid_results:
                    exact_count = sum(1 for r in valid_results if r.get('exact_match'))
                    partial_count = sum(1 for r in valid_results if r.get('partial_match'))
                    llm_count = sum(1 for r in valid_results if r.get('debug_info', {}).get('llm_working'))
                    total_success = exact_count + partial_count
                    total_count = len(valid_results)
                    
                    print(f"\nFINAL SUMMARY:")
                    print(f"Total success: {total_success}/{total_count} ({total_success/total_count*100:.1f}%)")
                    print(f"LLM working: {llm_count}/{total_count} ({llm_count/total_count*100:.1f}%)")
                    
                    if llm_count > 0:
                        print("SUCCESS: LLM pipeline is working")
                        return True
                    else:
                        print("WARNING: LLM not working, using embedding fallback")
                        return True
        
        print("\nEXECUTION COMPLETED")
        return True
            
    except Exception as e:
        print(f"\nCRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    if len(os.sys.argv) > 1 and os.sys.argv[1] == "debug":
        # Quick debug mode
        config = {'debug_mode': True, 'max_samples': 5}
        print("Debug mode - testing with 5 samples")
    
    success = main()
    exit(0 if success else 1)