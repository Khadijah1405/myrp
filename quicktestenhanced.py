#!/usr/bin/env python3
"""
Enhanced Official CCS Taxonomy Medical Inference

Key Improvements:
1. Enhanced instruction: Focus on underlying conditions, not symptoms
2. Candidate reordering: Deprioritize generic categories
3. Context detection: Clinical context → specific disease categories

These changes address:
- Symptom vs. disease drift (chest pain → cardiac diseases)
- Generic catch-all bias (fewer "abnormal findings")
- Underlying vs. care-context mismatch (better context awareness)
"""

import os
import re
import gc
import json
import time
import difflib
import torch
import pandas as pd
from datetime import datetime
from typing import List, Dict, Set, Optional, Tuple
from collections import defaultdict, Counter
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from unsloth import FastLanguageModel
    UNSLOTH_OK = True
except Exception as e:
    print("❌ Unsloth not installed:", e)
    UNSLOTH_OK = False

# --------- Enhanced instructions and context detection ---------

ENHANCED_CCS_INSTRUCTION = (
    "You are a physician completing discharge coding using CCS categories. "
    "Analyze the clinical presentation to identify the underlying MEDICAL CONDITION "
    "or DISEASE that explains the patient's presentation. "
    "\nIMPORTANT GUIDELINES:"
    "\n• Choose the underlying DISEASE, not presenting symptoms"
    "\n• If patient has chest pain + cardiac markers → choose cardiac disease (NOT 'chest pain')"
    "\n• If patient getting treatment → choose treatment category when appropriate"
    "\n• Avoid generic categories unless no specific condition fits"
    "\n• You MUST choose EXACTLY ONE option number from the CCS categories below."
)

def normalize_ccs_label(s: str) -> str:
    """Normalize CCS category labels"""
    if not s:
        return ""
    
    normalized = s.strip().lower()
    normalized = re.sub(r'\s+', ' ', normalized)
    normalized = re.sub(r'[^\w\s;,()-]', '', normalized)
    
    return normalized

def load_official_ccs_taxonomy(hcup_csv_path: str) -> Set[str]:
    """Load official CCS/CCSR categories from HCUP mapping file"""
    print(f"📋 Loading official CCS/CCSR taxonomy from: {hcup_csv_path}")
    
    if not os.path.exists(hcup_csv_path):
        raise FileNotFoundError(f"HCUP mappings file not found: {hcup_csv_path}")
    
    try:
        df = pd.read_csv(hcup_csv_path)
        print(f"✓ Loaded CSV with {len(df)} rows and columns: {list(df.columns)}")
        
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
        
        print(f"✓ Extracted {len(categories)} unique official CCS/CCSR categories")
        print(f"  Skipped {invalid_count} invalid/empty entries")
        
        # Show sample categories
        print(f"\n📋 Sample official CCS categories:")
        sorted_categories = sorted(categories)
        for i, category in enumerate(sorted_categories[:20]):
            print(f"  {i+1:2d}. {category}")
        
        if len(categories) > 20:
            print(f"  ... and {len(categories) - 20} more categories")
        
        return categories
        
    except Exception as e:
        print(f"❌ Error loading HCUP taxonomy: {e}")
        raise

# --------- Clinical context detection ---------

class ClinicalContextDetector:
    """Detect clinical context to guide candidate selection"""
    
    def __init__(self):
        # Define clinical context patterns
        self.context_patterns = {
            'cardiac': {
                'symptoms': ['chest pain', 'shortness of breath', 'dyspnea', 'chest discomfort'],
                'findings': ['elevated troponin', 'cardiac enzymes', 'abnormal ecg', 'st elevation', 
                           'heart murmur', 's3 gallop', 'cardiac catheterization'],
                'conditions': ['myocardial infarction', 'heart failure', 'cardiac arrest', 'coronary artery disease']
            },
            
            'respiratory': {
                'symptoms': ['cough', 'shortness of breath', 'wheezing', 'sputum'],
                'findings': ['infiltrate', 'consolidation', 'pneumonia', 'oxygen saturation', 'copd'],
                'conditions': ['pneumonia', 'chronic obstructive pulmonary disease', 'asthma', 'respiratory failure']
            },
            
            'gastrointestinal': {
                'symptoms': ['abdominal pain', 'nausea', 'vomiting', 'diarrhea', 'bleeding'],
                'findings': ['gi bleeding', 'melena', 'hematochezia', 'endoscopy', 'colonoscopy'],
                'conditions': ['gastrointestinal hemorrhage', 'inflammatory bowel disease', 'liver disease']
            },
            
            'neurological': {
                'symptoms': ['headache', 'weakness', 'confusion', 'altered mental status'],
                'findings': ['ct head', 'mri brain', 'stroke', 'seizure', 'neurological deficit'],
                'conditions': ['cerebrovascular disease', 'seizure disorder', 'encephalopathy']
            },
            
            'oncology_treatment': {
                'keywords': ['chemotherapy', 'radiation', 'radiotherapy', 'chemo', 'treatment', 'maintenance'],
                'conditions': ['maintenance chemotherapy', 'radiotherapy', 'cancer treatment']
            },
            
            'infectious': {
                'symptoms': ['fever', 'chills', 'infection'],
                'findings': ['positive blood culture', 'sepsis', 'bacteremia', 'elevated white count'],
                'conditions': ['septicemia', 'pneumonia', 'urinary tract infection']
            }
        }
    
    def detect_primary_context(self, clinical_text: str) -> Tuple[str, float]:
        """Detect primary clinical context and confidence"""
        text_lower = clinical_text.lower()
        context_scores = {}
        
        for context_name, patterns in self.context_patterns.items():
            score = 0
            total_checks = 0
            
            for pattern_type, pattern_list in patterns.items():
                for pattern in pattern_list:
                    total_checks += 1
                    if pattern in text_lower:
                        # Weight different pattern types
                        if pattern_type == 'conditions':
                            score += 3  # Strong evidence
                        elif pattern_type == 'findings':
                            score += 2  # Moderate evidence
                        else:  # symptoms/keywords
                            score += 1  # Weak evidence
            
            if total_checks > 0:
                context_scores[context_name] = score / total_checks
        
        if context_scores:
            best_context = max(context_scores.items(), key=lambda x: x[1])
            return best_context[0], best_context[1]
        
        return 'general', 0.0
    
    def get_context_keywords(self, context: str) -> List[str]:
        """Get keywords for specific context"""
        if context in self.context_patterns:
            keywords = []
            for pattern_list in self.context_patterns[context].values():
                keywords.extend(pattern_list)
            return keywords
        return []

# --------- Enhanced BERT retrieval with context awareness ---------

class EnhancedCCSRetriever:
    """BERT-based retrieval with context awareness and candidate reordering"""
    
    def __init__(self, official_categories: Set[str]):
        self.official_categories = list(official_categories)
        self.encoder = None
        self.category_embeddings = None
        self.context_detector = ClinicalContextDetector()
        
        # Define generic categories to deprioritize
        self.generic_categories = [
            'abnormal findings without diagnosis',
            'other general signs and symptoms',
            'nonspecific chest pain',
            'abdominal pain',
            'other specified',
            'unspecified'
        ]
        
        print(f"🧠 Enhanced retriever for {len(self.official_categories)} CCS categories")
        self._load_encoder_and_build_index()
    
    def _load_encoder_and_build_index(self):
        """Load BERT encoder and compute embeddings"""
        print("🔄 Loading enhanced BERT encoder...")
        
        try:
            models_to_try = ["all-MiniLM-L6-v2", "all-mpnet-base-v2"]
            
            self.encoder = None
            for model_name in models_to_try:
                try:
                    print(f"  Trying: {model_name}")
                    self.encoder = SentenceTransformer(model_name)
                    print(f"  ✓ Successfully loaded: {model_name}")
                    break
                except Exception as e:
                    print(f"  ❌ Failed to load {model_name}: {e}")
                    continue
            
            if self.encoder is None:
                raise RuntimeError("Could not load any BERT model")
            
            # Compute embeddings for all official categories
            print(f"🔍 Computing BERT embeddings for {len(self.official_categories)} categories...")
            t0 = time.time()
            
            self.category_embeddings = self.encoder.encode(
                self.official_categories,
                batch_size=32,
                show_progress_bar=True,
                convert_to_tensor=False,
                normalize_embeddings=True
            )
            
            elapsed = time.time() - t0
            print(f"✓ Built enhanced embedding index in {elapsed:.1f}s")
            
        except Exception as e:
            print(f"❌ Error building enhanced index: {e}")
            self.encoder = None
            self.category_embeddings = None
    
    def _reorder_candidates_by_specificity(self, candidates: List[str], context: str) -> List[str]:
        """Reorder candidates to prioritize specific over generic"""
        specific_candidates = []
        generic_candidates = []
        
        for candidate in candidates:
            candidate_lower = candidate.lower()
            
            # Check if candidate is generic
            is_generic = any(generic_term in candidate_lower for generic_term in self.generic_categories)
            
            if is_generic:
                generic_candidates.append(candidate)
            else:
                specific_candidates.append(candidate)
        
        # Further prioritize by context relevance
        if context != 'general':
            context_keywords = self.context_detector.get_context_keywords(context)
            context_relevant = []
            context_other = []
            
            for candidate in specific_candidates:
                candidate_lower = candidate.lower()
                is_relevant = any(keyword in candidate_lower for keyword in context_keywords[:10])
                
                if is_relevant:
                    context_relevant.append(candidate)
                else:
                    context_other.append(candidate)
            
            # Final order: context-relevant specific, other specific, generic
            return context_relevant + context_other + generic_candidates
        
        # Default order: specific first, generic last
        return specific_candidates + generic_candidates
    
    def retrieve_candidates(self, clinical_text: str, top_k: int = 40) -> Tuple[List[str], str]:
        """Retrieve context-aware candidates"""
        if not self.encoder or not clinical_text.strip():
            print("  Warning: No encoder or empty text")
            return self.official_categories[:top_k], 'general'
        
        try:
            # Detect clinical context first
            context, confidence = self.context_detector.detect_primary_context(clinical_text)
            print(f"  Detected context: {context} (confidence: {confidence:.3f})")
            
            # Clean clinical text
            clean_text = self._clean_clinical_text(clinical_text)
            if not clean_text:
                return self.official_categories[:top_k], context
            
            # Encode clinical text
            text_embedding = self.encoder.encode(
                [clean_text],
                convert_to_tensor=False,
                normalize_embeddings=True
            )
            
            # Compute similarities
            similarities = cosine_similarity(text_embedding, self.category_embeddings).flatten()
            
            # Get more candidates initially for reordering
            top_indices = np.argsort(similarities)[::-1][:60]  # Get top 60 first
            initial_candidates = [self.official_categories[i] for i in top_indices]
            
            # Reorder by specificity and context
            reordered_candidates = self._reorder_candidates_by_specificity(initial_candidates, context)
            
            # Take final top_k
            final_candidates = reordered_candidates[:top_k]
            
            # Debug output
            print(f"  Enhanced retrieval:")
            print(f"    Top 3 after reordering:")
            for i in range(min(3, len(final_candidates))):
                print(f"      {i+1}. {final_candidates[i][:50]}...")
            
            return final_candidates, context
            
        except Exception as e:
            print(f"  Enhanced retrieval error: {e}")
            return self.official_categories[:top_k], 'general'
    
    def _clean_clinical_text(self, text: str) -> str:
        """Extract relevant clinical content"""
        if not text:
            return ""
        
        # Remove formatting
        clean = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
        clean = re.sub(r'\*([^*]+)\*', r'\1', clean)
        
        # Medical keywords for relevance
        medical_indicators = [
            'chief complaint', 'history', 'symptoms', 'exam', 'findings',
            'chest pain', 'shortness of breath', 'abdominal pain', 'fever',
            'nausea', 'vomiting', 'cough', 'dyspnea', 'hypertension',
            'diabetes', 'infection', 'surgery', 'bleeding', 'pain',
            'elevated', 'decreased', 'abnormal', 'positive', 'negative',
            'patient', 'presents', 'admits', 'complains', 'troponin',
            'chemotherapy', 'radiation', 'treatment'
        ]
        
        # Extract relevant sentences
        sentences = clean.split('.')
        relevant_sentences = []
        
        for sentence in sentences[:12]:
            sentence = sentence.strip()
            if len(sentence) > 10:
                sentence_lower = sentence.lower()
                if any(indicator in sentence_lower for indicator in medical_indicators):
                    relevant_sentences.append(sentence)
        
        # Fallback to first sentences if none found
        if not relevant_sentences:
            relevant_sentences = [s.strip() for s in sentences[:6] if len(s.strip()) > 10]
        
        result = '. '.join(relevant_sentences[:8])
        return result[:1200]

# --------- Enhanced constrained inference ---------

class EnhancedCCSInference:
    """Enhanced medical inference with context awareness"""
    
    def __init__(self, hcup_mappings_csv: str, debug_mode: bool = False):
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.debug_mode = debug_mode
        
        # Load official CCS taxonomy
        self.official_categories = load_official_ccs_taxonomy(hcup_mappings_csv)
        self.retriever = EnhancedCCSRetriever(self.official_categories)
        
        print(f"🏥 Enhanced CCS Inference System initialized")
        print(f"   Device: {self.device}")
        print(f"   Categories: {len(self.official_categories)} official CCS/CCSR")
        print(f"   Enhanced features: Context detection, candidate reordering")

    def load_model(self):
        """Load Llama model"""
        if not UNSLOTH_OK:
            raise RuntimeError("Unsloth not available")
        
        print("🤖 Loading Llama-3-8B model...")
        t0 = time.time()
        
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name="unsloth/llama-3-8b-bnb-4bit",
            max_seq_length=4096,
            dtype=None,
            load_in_4bit=True,
            device_map="auto",
        )
        
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        FastLanguageModel.for_inference(self.model)
        self.model.eval()
        torch.set_grad_enabled(False)
        
        print(f"✓ Model loaded in {time.time()-t0:.1f}s")

    def extract_clinical_text(self, messages: List[Dict[str, str]]) -> str:
        """Extract clinical text from messages"""
        clinical_text = ""
        
        for message in messages:
            if message.get("role") == "user":
                content = message.get("content", "")
                # Basic formatting cleanup
                content = re.sub(r'\*\*([^*]+)\*\*', r'\1', content)
                content = re.sub(r'\*([^*]+)\*', r'\1', content)
                clinical_text += " " + content
        
        return re.sub(r'\s+', ' ', clinical_text.strip())[:2000]

    def create_enhanced_prompt(self, clinical_text: str, candidates: List[str], context: str) -> str:
        """Create enhanced prompt with context-specific examples"""
        
        # Context-specific examples
        examples = ""
        if context == 'cardiac':
            examples = """
Examples of correct CCS coding for cardiac cases:
• Patient with chest pain + elevated troponin → "Acute myocardial infarction" (NOT "nonspecific chest pain")
• Patient with dyspnea + edema + low EF → "Heart failure" (NOT "shortness of breath")
• Patient with chest pain, normal cardiac workup → "Nonspecific chest pain" (only if no specific condition found)
"""
        elif context == 'oncology_treatment':
            examples = """
Examples of correct CCS coding for cancer treatment:
• Patient getting chemotherapy for known cancer → "Maintenance chemotherapy; radiotherapy"
• Patient with complications from chemo → "Complications of surgical procedures or medical care"
"""
        elif context == 'respiratory':
            examples = """
Examples of correct CCS coding for respiratory cases:
• Patient with cough + infiltrate on chest x-ray → "Pneumonia" (NOT "cough")
• Patient with COPD exacerbation → "Chronic obstructive pulmonary disease" (NOT "shortness of breath")
"""
        
        # Build options text
        options_text = "\n".join([
            f"{i+1}. {category}" for i, category in enumerate(candidates[:40])
        ])
        
        # Create full prompt
        prompt = (
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n"
            f"{ENHANCED_CCS_INSTRUCTION}"
            f"{examples}"
            "<|eot_id|><|start_header_id|>user<|end_header_id|>\n"
            f"Clinical Data:\n{clinical_text}\n\n"
            f"Official CCS/CCSR Categories:\n{options_text}\n\n"
            "Choose the underlying medical condition or appropriate care context (number only):"
            "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n"
        )
        
        return prompt

    def enhanced_llm_predict(self, clinical_text: str, candidates: List[str], context: str) -> str:
        """Enhanced LLM prediction with context awareness"""
        if not self.model or not candidates:
            return ""
        
        # Create enhanced prompt
        prompt = self.create_enhanced_prompt(clinical_text, candidates, context)
        
        try:
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=3800  # Increased for examples
            )
            
            if self.device == "cuda":
                inputs = inputs.to("cuda")
            
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=inputs.input_ids,
                    max_new_tokens=5,
                    temperature=0.0,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            
            generated = outputs[0][inputs.input_ids.shape[1]:]
            response = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
            
            if self.debug_mode:
                print(f"    Enhanced LLM response: '{response}'")
            
            # Parse choice number
            choice_num = self._parse_choice_number(response)
            
            if 1 <= choice_num <= len(candidates):
                selected = candidates[choice_num - 1]
                if self.debug_mode:
                    print(f"    Enhanced selection {choice_num}: '{selected}'")
                return selected
            else:
                if self.debug_mode:
                    print(f"    Invalid choice {choice_num}, using top candidate")
                return candidates[0] if candidates else ""
                
        except Exception as e:
            if self.debug_mode:
                print(f"    Enhanced LLM error: {e}")
            return candidates[0] if candidates else ""

    def _parse_choice_number(self, response: str) -> int:
        """Extract choice number from response"""
        clean_response = re.sub(r'[^\d]', '', response)
        try:
            return int(clean_response) if clean_response else 0
        except ValueError:
            return 0

    def validate_prediction(self, prediction: str, clinical_text: str, context: str) -> str:
        """Validate prediction and provide warnings"""
        text_lower = clinical_text.lower()
        pred_lower = prediction.lower()
        
        # Check for common issues
        if context == 'cardiac' and 'chest pain' in pred_lower and any(
            term in text_lower for term in ['troponin', 'cardiac enzymes', 'heart failure', 'mi', 'myocardial']
        ):
            if self.debug_mode:
                print(f"    ⚠️  Warning: Chose symptom '{prediction}' despite cardiac disease evidence")
        
        return prediction

    def predict_one_enhanced(self, messages: List[Dict[str, str]], sample_id: int = 0) -> Tuple[str, dict]:
        """Enhanced prediction with context awareness"""
        if self.debug_mode:
            print(f"\n🏥 Enhanced prediction for sample {sample_id}:")
        
        # Extract clinical text
        clinical_text = self.extract_clinical_text(messages)
        if not clinical_text:
            return "", {"method": "no_text", "context": "none"}
        
        # Retrieve context-aware candidates
        candidates, context = self.retriever.retrieve_candidates(clinical_text, top_k=40)
        
        if self.debug_mode:
            print(f"    Context: {context}")
            print(f"    Candidates: {len(candidates)} (reordered)")
        
        # Enhanced LLM prediction
        llm_prediction = self.enhanced_llm_predict(clinical_text, candidates, context)
        
        # Validate prediction
        final_prediction = self.validate_prediction(llm_prediction, clinical_text, context)
        
        # Fallback to top candidate if needed
        if not final_prediction:
            final_prediction = candidates[0] if candidates else ""
        
        debug_info = {
            "method": "enhanced_llm" if llm_prediction else "top_candidate",
            "context": context,
            "candidates_count": len(candidates),
            "llm_prediction": llm_prediction,
            "clinical_text_length": len(clinical_text)
        }
        
        if self.debug_mode:
            print(f"    Final enhanced: '{final_prediction}'")
        
        return final_prediction, debug_info

    def run_enhanced_inference(self, input_jsonl: str, output_json: str, max_samples: Optional[int] = None):
        """Run enhanced inference"""
        
        print("🏥 ENHANCED CCS MEDICAL INFERENCE")
        print("=" * 80)
        print(f"Input JSONL:      {input_jsonl}")
        print(f"Output JSON:      {output_json}")
        print(f"Max samples:      {max_samples or 'All'}")
        print("Enhanced features:")
        print("  ✓ Context-aware disease detection")
        print("  ✓ Candidate reordering (specific > generic)")
        print("  ✓ Enhanced instructions (condition > symptom)")
        
        if not os.path.exists(input_jsonl):
            raise FileNotFoundError(f"Input file not found: {input_jsonl}")

        # Load test data
        with open(input_jsonl, "r", encoding="utf-8") as f:
            items = [json.loads(line) for line in f]
        
        if max_samples:
            items = items[:max_samples]

        # Load model
        if self.model is None:
            self.load_model()

        results = []
        method_stats = Counter()
        context_stats = Counter()
        
        t0 = time.time()
        print(f"\n🔄 Starting enhanced inference on {len(items)} samples...")
        print("=" * 80)

        for i, ex in enumerate(items):
            try:
                pred_raw, debug_info = self.predict_one_enhanced(ex["messages"], i)
                
                tgt_raw = ex.get("target_diagnosis", "")
                
                # Normalize both
                pred_norm = normalize_ccs_label(pred_raw)
                tgt_norm = normalize_ccs_label(tgt_raw)
                
                method_stats[debug_info["method"]] += 1
                context_stats[debug_info["context"]] += 1

                result = {
                    "idx": i,
                    "subject_id": ex.get("subject_id"),
                    "hadm_id": ex.get("hadm_id"),
                    "predicted_raw": pred_raw,
                    "predicted_norm": pred_norm,
                    "target_raw": tgt_raw,
                    "target_norm": tgt_norm,
                    "debug_info": debug_info,
                    "enhanced_version": True,
                    "timestamp": datetime.now().isoformat(),
                }

                results.append(result)

                # Progress
                if (i + 1) % 10 == 0 or i < 20:
                    print(f"[{i+1:3d}/{len(items):3d}] {pred_raw[:60]}...")

                # Memory cleanup
                if (i + 1) % 5 == 0:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            except Exception as e:
                print(f"❌ Error on sample {i}: {e}")
                results.append({
                    "idx": i,
                    "error": str(e),
                    "timestamp": datetime.now().isoformat(),
                })

        # Save results with enhanced metadata
        output_data = {
            "results": results,
            "method_stats": dict(method_stats),
            "context_stats": dict(context_stats),
            "config": {
                "input_file": input_jsonl,
                "total_samples": len(items),
                "official_ccs_categories": len(self.official_categories),
                "approach": "enhanced_ccs_constrained",
                "features": ["context_detection", "candidate_reordering", "enhanced_instructions"]
            }
        }
        
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)

        elapsed = time.time() - t0
        print("=" * 80)
        print(f"✓ Enhanced inference completed in {elapsed:.1f}s")
        print(f"✓ Results saved to {output_json}")
        
        # Enhanced statistics
        print(f"\n📊 METHOD STATISTICS:")
        total_valid = sum(method_stats.values())
        for method, count in method_stats.most_common():
            pct = count / total_valid * 100 if total_valid > 0 else 0
            print(f"  {method:20s}: {count:3d} ({pct:5.1f}%)")
        
        print(f"\n🔍 CONTEXT DETECTION:")
        for context, count in context_stats.most_common():
            pct = count / total_valid * 100 if total_valid > 0 else 0
            print(f"  {context:20s}: {count:3d} ({pct:5.1f}%)")
        
        return results

    def evaluate_enhanced_results(self, results_json: str):
        """Evaluate enhanced results"""
        print(f"\n📊 ENHANCED CCS EVALUATION")
        print("=" * 80)

        with open(results_json, "r", encoding="utf-8") as f:
            data = json.load(f)

        results = data.get("results", [])
        context_stats = data.get("context_stats", {})
        
        valid_results = [r for r in results if "predicted_norm" in r and "target_norm" in r]
        
        print(f"Total samples: {len(results)}")
        print(f"Valid results: {len(valid_results)}")
        print(f"Enhanced features active: {data.get('config', {}).get('features', [])}")
        
        if not valid_results:
            print("No valid results to evaluate")
            return

        # Calculate matches
        exact_matches = 0
        partial_matches = 0
        
        # Analyze by context
        context_performance = defaultdict(lambda: {'total': 0, 'exact': 0, 'partial': 0})
        
        for r in valid_results:
            tgt = r.get("target_norm", "")
            pred = r.get("predicted_norm", "")
            context = r.get("debug_info", {}).get("context", "unknown")
            
            context_performance[context]['total'] += 1
            
            if tgt and pred:
                if tgt == pred:
                    exact_matches += 1
                    context_performance[context]['exact'] += 1
                elif self._calculate_similarity(tgt, pred) > 0.7:
                    partial_matches += 1
                    context_performance[context]['partial'] += 1

        total = len(valid_results)
        no_matches = total - exact_matches - partial_matches
        
        print(f"\n📈 ENHANCED RESULTS:")
        print(f"Exact matches:     {exact_matches:3d}/{total:3d} ({exact_matches/total*100:5.1f}%)")
        print(f"Partial matches:   {partial_matches:3d}/{total:3d} ({partial_matches/total*100:5.1f}%)")
        print(f"No matches:        {no_matches:3d}/{total:3d} ({no_matches/total*100:5.1f}%)")
        print(f"Valid predictions: {total:3d}/{total:3d} (100.0%) ← Enhanced CCS")
        
        # Performance by context
        print(f"\n🔍 PERFORMANCE BY CONTEXT:")
        for context, perf in context_performance.items():
            if perf['total'] > 0:
                exact_pct = perf['exact'] / perf['total'] * 100
                partial_pct = perf['partial'] / perf['total'] * 100
                print(f"  {context:15s}: {perf['exact']:2d}/{perf['total']:2d} exact ({exact_pct:4.1f}%), {perf['partial']:2d} partial ({partial_pct:4.1f}%)")

        # Check for symptom vs disease improvements
        symptom_categories = ['nonspecific chest pain', 'abdominal pain', 'abnormal findings without diagnosis']
        symptom_predictions = sum(1 for r in valid_results 
                                if any(symptom in r.get("predicted_norm", "").lower() 
                                      for symptom in symptom_categories))
        
        print(f"\n🎯 ENHANCEMENT ANALYSIS:")
        print(f"Symptom-category predictions: {symptom_predictions}/{total} ({symptom_predictions/total*100:.1f}%)")
        print(f"Disease-category predictions: {total-symptom_predictions}/{total} ({(total-symptom_predictions)/total*100:.1f}%)")
        
        # Show top predictions and targets
        target_counts = Counter()
        pred_counts = Counter()
        
        for r in valid_results:
            tgt = r.get("target_norm", "")
            pred = r.get("predicted_norm", "")
            if tgt:
                target_counts[tgt] += 1
            if pred:
                pred_counts[pred] += 1

        print(f"\n🎯 TOP TARGET CATEGORIES:")
        for category, count in target_counts.most_common(10):
            print(f"  {count:2d}x  {category}")

        print(f"\n🔮 TOP PREDICTED CATEGORIES:")
        for category, count in pred_counts.most_common(10):
            print(f"  {count:2d}x  {category}")
        
        # Show examples of improvements
        print(f"\n🎉 SAMPLE EXACT MATCHES:")
        exact_examples = []
        for r in valid_results[:50]:
            if r.get("target_norm") == r.get("predicted_norm"):
                exact_examples.append({
                    'diagnosis': r.get("target_norm"),
                    'context': r.get("debug_info", {}).get("context", "unknown")
                })
                if len(exact_examples) >= 5:
                    break

        for i, example in enumerate(exact_examples, 1):
            print(f"  {i}. {example['diagnosis']} (context: {example['context']})")

        # Show potential improvements (cardiac cases)
        print(f"\n💡 CARDIAC CASE ANALYSIS:")
        cardiac_cases = [r for r in valid_results if r.get("debug_info", {}).get("context") == "cardiac"]
        if cardiac_cases:
            cardiac_exact = sum(1 for r in cardiac_cases if r.get("target_norm") == r.get("predicted_norm"))
            cardiac_chest_pain = sum(1 for r in cardiac_cases if "chest pain" in r.get("predicted_norm", "").lower())
            print(f"  Cardiac context cases: {len(cardiac_cases)}")
            print(f"  Cardiac exact matches: {cardiac_exact}/{len(cardiac_cases)} ({cardiac_exact/len(cardiac_cases)*100:.1f}%)")
            print(f"  Still predicting 'chest pain': {cardiac_chest_pain}/{len(cardiac_cases)} ({cardiac_chest_pain/len(cardiac_cases)*100:.1f}%)")
        else:
            print(f"  No cardiac context cases found")

        # Show respiratory case analysis
        print(f"\n🫁 RESPIRATORY CASE ANALYSIS:")
        respiratory_cases = [r for r in valid_results if r.get("debug_info", {}).get("context") == "respiratory"]
        if respiratory_cases:
            resp_exact = sum(1 for r in respiratory_cases if r.get("target_norm") == r.get("predicted_norm"))
            print(f"  Respiratory context cases: {len(respiratory_cases)}")
            print(f"  Respiratory exact matches: {resp_exact}/{len(respiratory_cases)} ({resp_exact/len(respiratory_cases)*100:.1f}%)")
        else:
            print(f"  No respiratory context cases found")

        # Show oncology treatment analysis
        print(f"\n🧬 ONCOLOGY TREATMENT ANALYSIS:")
        oncology_cases = [r for r in valid_results if r.get("debug_info", {}).get("context") == "oncology_treatment"]
        if oncology_cases:
            onc_exact = sum(1 for r in oncology_cases if r.get("target_norm") == r.get("predicted_norm"))
            onc_chemo = sum(1 for r in oncology_cases if "chemotherapy" in r.get("predicted_norm", "").lower() or "radiotherapy" in r.get("predicted_norm", "").lower())
            print(f"  Oncology treatment cases: {len(oncology_cases)}")
            print(f"  Oncology exact matches: {onc_exact}/{len(oncology_cases)} ({onc_exact/len(oncology_cases)*100:.1f}%)")
            print(f"  Treatment-related predictions: {onc_chemo}/{len(oncology_cases)} ({onc_chemo/len(oncology_cases)*100:.1f}%)")
        else:
            print(f"  No oncology treatment context cases found")

    def _calculate_similarity(self, a: str, b: str) -> float:
        """Calculate word overlap similarity"""
        if not a or not b:
            return 0.0
        
        words_a = set(a.lower().split())
        words_b = set(b.lower().split())
        
        if not words_a or not words_b:
            return 0.0
        
        intersection = len(words_a & words_b)
        union = len(words_a | words_b)
        
        return intersection / union if union > 0 else 0.0


def main():
    """Main function for enhanced CCS inference"""
    
    # Configuration
    hcup_mappings = os.environ.get("HCUP_MAPPINGS", "final_hcup_mappings.csv")
    input_jsonl = os.environ.get("INFER_INPUT", "1000test_qa_format.jsonl")
    output_json = os.environ.get("INFER_OUTPUT", "enhanced_ccs_predictions.json")
    max_samples_env = os.environ.get("INFER_MAX_SAMPLES", "1000")
    debug_mode = os.environ.get("INFER_DEBUG", "false").lower() == "true"
    
    try:
        max_samples = int(max_samples_env) if max_samples_env else None
    except ValueError:
        max_samples = 100

    print("🏥 ENHANCED CCS MEDICAL INFERENCE")
    print("=" * 90)
    print(f"HCUP mappings:    {hcup_mappings}")
    print(f"Input JSONL:      {input_jsonl}")
    print(f"Output JSON:      {output_json}")
    print(f"Max samples:      {max_samples}")
    print(f"Debug mode:       {debug_mode}")
    print("\n🚀 ENHANCED FEATURES:")
    print("  ✓ Context-aware disease detection (cardiac, respiratory, etc.)")
    print("  ✓ Candidate reordering (specific diseases > generic symptoms)")
    print("  ✓ Enhanced instructions (underlying condition > presenting symptom)")
    print("  ✓ Context-specific examples in prompts")
    print("  ✓ Prediction validation and warnings")
    print("\n🎯 EXPECTED IMPROVEMENTS:")
    print("  • Fewer 'nonspecific chest pain' for cardiac diseases")
    print("  • Fewer 'abnormal findings without diagnosis'")
    print("  • Better cardiac: chest pain + troponin → myocardial infarction")
    print("  • Better oncology: chemo context → maintenance chemotherapy")
    
    # Check required files
    missing_files = []
    if not os.path.exists(hcup_mappings):
        missing_files.append(hcup_mappings)
    if not os.path.exists(input_jsonl):
        missing_files.append(input_jsonl)
    
    if missing_files:
        print(f"\n❌ Missing required files:")
        for f in missing_files:
            print(f"  - {f}")
        return

    try:
        # Create enhanced inference system
        inference = EnhancedCCSInference(
            hcup_mappings_csv=hcup_mappings,
            debug_mode=debug_mode
        )
        
        # Run enhanced inference
        results = inference.run_enhanced_inference(
            input_jsonl=input_jsonl,
            output_json=output_json,
            max_samples=max_samples
        )
        
        if results:
            # Evaluate enhanced results
            inference.evaluate_enhanced_results(output_json)
            
            print(f"\n🎉 ENHANCED CCS INFERENCE COMPLETED!")
            print("=" * 90)
            print(f"✓ Context-aware clinical reasoning")
            print(f"✓ Prioritized specific diseases over symptoms")
            print(f"✓ Enhanced prompting with medical examples")
            print(f"✓ Official HCUP CCS/CCSR taxonomy")
            print(f"✓ Should see reduced symptom-category bias")
            print(f"✓ Should see improved cardiac/respiratory/oncology cases")
            
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()