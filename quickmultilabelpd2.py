#!/usr/bin/env python3
"""
Medical BERT CCS Selector with Enhanced Descriptions
- Uses clinical text and enhanced CCS descriptions from mapping file
- Uses medical BERT model for better clinical understanding
- Selects best CCS description via cosine similarity
"""

import os
import re
import json
import pandas as pd
import numpy as np
from collections import Counter, defaultdict
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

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

def create_clinical_text(row, text_columns):
    """Create clinical text from multiple columns"""
    clinical_parts = []
    for field in text_columns:
        if field in row and pd.notna(row[field]):
            content = str(row[field]).strip()
            if content and len(content) > 10:
                # Remove discharge sections and add to clinical text
                cleaned_content = remove_discharge_sections(content)
                if cleaned_content:
                    clinical_parts.append(f"{field}: {cleaned_content}")
    
    if clinical_parts:
        return " | ".join(clinical_parts)
    else:
        return ""

def load_enhanced_ccs_descriptions(mapping_csv_path: str) -> Dict[str, str]:
    """Load enhanced CCS descriptions from mapping file"""
    print(f"Loading enhanced CCS descriptions from: {mapping_csv_path}")
    
    df = pd.read_csv(mapping_csv_path)
    
    # Create mapping from category description to enhanced description
    ccs_description_map = {}
    
    for idx, row in df.iterrows():
        category_desc = str(row.get('category_description', '')).strip()
        icd_desc = str(row.get('icd_description', '')).strip()
        
        if category_desc and len(category_desc) > 5:
            if category_desc not in ccs_description_map:
                ccs_description_map[category_desc] = []
            
            # Add ICD description if it provides additional context
            if icd_desc and len(icd_desc) > 5 and icd_desc != category_desc:
                ccs_description_map[category_desc].append(icd_desc)
    
    # Create enhanced descriptions by combining category name with related ICD descriptions
    enhanced_descriptions = {}
    for category_desc, icd_descriptions in ccs_description_map.items():
        if icd_descriptions:
            # Take up to 3 most common ICD descriptions to avoid overwhelming
            unique_icd_descs = list(set(icd_descriptions))[:3]
            enhanced_desc = f"{category_desc}. Related conditions: {'; '.join(unique_icd_descs)}"
        else:
            enhanced_desc = category_desc
        
        enhanced_descriptions[category_desc] = enhanced_desc
    
    print(f"Created enhanced descriptions for {len(enhanced_descriptions)} CCS categories")
    
    # Show sample enhanced descriptions
    print("Sample enhanced descriptions:")
    for i, (original, enhanced) in enumerate(list(enhanced_descriptions.items())[:3]):
        print(f"  Original: {original}")
        print(f"  Enhanced: {enhanced[:100]}...")
        print()
    
    return enhanced_descriptions

def normalize_text(text: str) -> str:
    """Normalize text for better similarity matching"""
    if not text:
        return ""
    
    # Convert to lowercase
    text = str(text).strip().lower()
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove common medical abbreviations that might confuse matching
    # Keep this minimal to preserve medical meaning
    text = re.sub(r'\b(and|or|with|without)\b', ' ', text)
    
    # Remove punctuation but keep hyphens (important in medical terms)
    text = re.sub(r'[^\w\s\-]', ' ', text)
    
    # Clean up extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def parse_ccs_descriptions(descriptions_str) -> List[str]:
    """Parse semicolon-separated CCS descriptions"""
    if pd.isna(descriptions_str):
        return []
    
    try:
        if isinstance(descriptions_str, str):
            # Split by semicolon and clean
            descriptions = [desc.strip() for desc in descriptions_str.split(';')]
            valid_descriptions = [desc for desc in descriptions if desc and len(desc) > 3]
            return valid_descriptions
        return []
    except Exception as e:
        return []

class MedicalBERTSelector:
    """Medical BERT-based similarity selector with enhanced CCS descriptions"""
    
    def __init__(self, mapping_csv_path: str = "final_hcup_mappings.csv"):
        print("Loading Medical BERT model for clinical similarity matching...")
        
        # Try medical BERT models in order of preference
        medical_models = [
            "emilyalsentzer/Bio_ClinicalBERT",  # Clinical BERT trained on MIMIC
            "dmis-lab/biobert-base-cased-v1.1",  # BioBERT
            "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",  # PubMedBERT
            "all-MiniLM-L6-v2"  # Fallback to general model
        ]
        
        self.encoder = None
        for model_name in medical_models:
            try:
                print(f"Trying to load: {model_name}")
                self.encoder = SentenceTransformer(model_name)
                print(f"Successfully loaded: {model_name}")
                break
            except Exception as e:
                print(f"Failed to load {model_name}: {e}")
                continue
        
        if self.encoder is None:
            raise Exception("Could not load any BERT model")
        
        # Load enhanced CCS descriptions
        self.enhanced_descriptions = load_enhanced_ccs_descriptions(mapping_csv_path)
        
        print("Medical BERT CCS Selector initialized successfully")
    
    def get_enhanced_ccs_descriptions(self, ccs_options: List[str]) -> List[str]:
        """Get enhanced descriptions for CCS options"""
        enhanced_options = []
        for option in ccs_options:
            enhanced_desc = self.enhanced_descriptions.get(option, option)
            enhanced_options.append(enhanced_desc)
        return enhanced_options
    
    def compute_similarity(self, clinical_text: str, ccs_descriptions: List[str]) -> Tuple[str, float, List[float]]:
        """
        Compute similarity between clinical text and enhanced CCS descriptions
        Returns: (best_original_description, best_score, all_scores)
        """
        if not clinical_text or not ccs_descriptions:
            return "", 0.0, []
        
        # Get enhanced descriptions for better matching
        enhanced_descriptions = self.get_enhanced_ccs_descriptions(ccs_descriptions)
        
        # Normalize texts
        normalized_clinical = normalize_text(clinical_text)
        normalized_enhanced = [normalize_text(desc) for desc in enhanced_descriptions]
        
        # Compute embeddings
        clinical_embedding = self.encoder.encode([normalized_clinical], normalize_embeddings=True)
        description_embeddings = self.encoder.encode(normalized_enhanced, normalize_embeddings=True)
        
        # Compute cosine similarities
        similarities = cosine_similarity(clinical_embedding, description_embeddings).flatten()
        
        # Find best match (return original description, not enhanced)
        best_idx = np.argmax(similarities)
        best_original_description = ccs_descriptions[best_idx]
        best_score = similarities[best_idx]
        
        return best_original_description, best_score, similarities.tolist()
    
    def evaluate_prediction(self, predicted_desc: str, target_desc: str) -> Dict:
        """Evaluate prediction against target"""
        if not predicted_desc or not target_desc:
            return {'exact_match': False, 'similarity': 0.0}
        
        pred_norm = normalize_text(predicted_desc)
        target_norm = normalize_text(target_desc)
        
        # Exact match
        if pred_norm == target_norm:
            return {'exact_match': True, 'similarity': 1.0}
        
        # Word overlap similarity
        pred_words = set(pred_norm.split())
        target_words = set(target_norm.split())
        
        if pred_words and target_words:
            intersection = len(pred_words & target_words)
            union = len(pred_words | target_words)
            similarity = intersection / union if union > 0 else 0.0
            
            return {'exact_match': False, 'similarity': similarity}
        
        return {'exact_match': False, 'similarity': 0.0}
    
    def run_test(self, max_samples: int = 1000, include_target_evaluation: bool = False):
        """Run Medical BERT similarity test with enhanced descriptions"""
        
        print("MEDICAL BERT SIMILARITY CCS SELECTOR TEST")
        print("=" * 50)
        
        # Define text columns to use for clinical text
        text_columns = [
            'Chief Complaint', 'History of Present Illness', 
            'Past Medical History', 'Physical Exam', 
            'Pertinent Results'
        ]
        
        # Load data
        df = pd.read_csv("textfinal_hcup_categories_FIXEDdischargesplit.csv", low_memory=False)
        print(f"Loaded CSV with {len(df)} rows and columns: {list(df.columns)}")
        
        # Check if required columns exist
        available_text_columns = [col for col in text_columns if col in df.columns]
        
        if 'hcup_all_descriptions' not in df.columns:
            print(f"ERROR: Missing required column: hcup_all_descriptions")
            return []
        
        if not available_text_columns:
            print(f"ERROR: None of the text columns found: {text_columns}")
            return []
        
        print(f"Using text columns: {available_text_columns}")
        print(f"Enhanced descriptions available for {len(self.enhanced_descriptions)} categories")
        
        results = []
        stats = {
            'total': 0,
            'high_confidence': 0,
            'medium_confidence': 0, 
            'low_confidence': 0,
            'very_low_confidence': 0,
            'skipped_missing_data': 0,
            'skipped_no_clinical_text': 0,
            'skipped_no_options': 0,
            'enhanced_matches': 0
        }
        
        if include_target_evaluation:
            stats.update({
                'exact_matches': 0,
                'high_similarity': 0,
                'target_in_options': 0
            })
        
        for idx, row in df.iterrows():
            if len(results) >= max_samples:
                break
            
            # Create clinical text from multiple columns
            clinical_text = create_clinical_text(row, available_text_columns)
            hcup_all_descriptions = row.get('hcup_all_descriptions', '')
            
            # Debug first few rows
            if idx < 3:
                print(f"Row {idx}: Clinical text='{clinical_text[:80]}...', hcup_all_descriptions='{str(hcup_all_descriptions)[:80]}...'")
            
            # Validate inputs
            if not hcup_all_descriptions or pd.isna(hcup_all_descriptions):
                stats['skipped_missing_data'] += 1
                continue
            
            if not clinical_text or len(clinical_text) < 20:
                stats['skipped_no_clinical_text'] += 1
                continue
            
            # Parse CCS options
            ccs_options = parse_ccs_descriptions(hcup_all_descriptions)
            if not ccs_options or len(ccs_options) < 2:
                stats['skipped_no_options'] += 1
                continue
            
            # Count enhanced matches
            enhanced_count = sum(1 for opt in ccs_options if opt in self.enhanced_descriptions)
            if enhanced_count > 0:
                stats['enhanced_matches'] += 1
            
            # Get Medical BERT similarity selection
            predicted_desc, confidence_score, all_scores = self.compute_similarity(clinical_text, ccs_options)
            
            # Update confidence stats
            stats['total'] += 1
            if confidence_score > 0.8:
                stats['high_confidence'] += 1
            elif confidence_score > 0.6:
                stats['medium_confidence'] += 1
            elif confidence_score > 0.4:
                stats['low_confidence'] += 1
            else:
                stats['very_low_confidence'] += 1
            
            result = {
                "idx": len(results),
                "subject_id": int(row.get('subject_id', 0)) if pd.notna(row.get('subject_id', 0)) else 0,
                "hadm_id": int(row.get('hadm_id', 0)) if pd.notna(row.get('hadm_id', 0)) else 0,
                "clinical_text": clinical_text,
                "predicted_desc": predicted_desc,
                "confidence_score": float(confidence_score),
                "ccs_options": ccs_options,
                "num_options": len(ccs_options),
                "enhanced_available": enhanced_count,
                "all_similarity_scores": [float(score) for score in all_scores]
            }
            
            # Target evaluation if requested
            if include_target_evaluation and 'hcup_primary_description' in df.columns:
                target_desc = str(row.get('hcup_primary_description', '')).strip()
                if target_desc:
                    target_in_options = target_desc in ccs_options
                    stats['target_in_options'] += target_in_options
                    
                    eval_result = self.evaluate_prediction(predicted_desc, target_desc)
                    if eval_result.get('exact_match'):
                        stats['exact_matches'] += 1
                    if eval_result.get('similarity', 0) > 0.7:
                        stats['high_similarity'] += 1
                    
                    result.update({
                        "target_desc": target_desc,
                        "target_in_options": target_in_options,
                        "exact_match": eval_result.get('exact_match', False),
                        "target_similarity": eval_result.get('similarity', 0.0)
                    })
            
            results.append(result)
            
            # Debug first few
            if len(results) <= 5:
                enhanced_info = f" ({enhanced_count} enhanced)" if enhanced_count > 0 else ""
                print(f"Sample {len(results)-1}:")
                print(f"  Clinical: {clinical_text[:80]}...")
                print(f"  Options ({len(ccs_options)}){enhanced_info}: {[opt[:25]+'...' for opt in ccs_options[:3]]}...")
                print(f"  Selected: {predicted_desc}")
                print(f"  Confidence: {confidence_score:.3f}")
                if include_target_evaluation and 'target_desc' in result:
                    print(f"  Target: {result['target_desc']}")
                    print(f"  Match: {result.get('exact_match', False)}")
                print()
            
            # Progress
            if len(results) % 100 == 0:
                conf_symbol = "HIGH" if confidence_score > 0.8 else "MED" if confidence_score > 0.6 else "LOW" if confidence_score > 0.4 else "VLOW"
                print(f"[{len(results):3d}/{max_samples:3d}] {conf_symbol} conf={confidence_score:.3f} ({len(ccs_options)} options, {enhanced_count} enhanced)")
        
        # Print debug stats
        print(f"\nProcessing Summary:")
        print(f"Rows processed: {idx + 1}")
        print(f"Skipped - missing hcup data: {stats['skipped_missing_data']}")
        print(f"Skipped - no clinical text: {stats['skipped_no_clinical_text']}")
        print(f"Skipped - no options: {stats['skipped_no_options']}")
        print(f"Valid cases: {stats['total']}")
        print(f"Cases with enhanced descriptions: {stats['enhanced_matches']}/{stats['total']} ({stats['enhanced_matches']/stats['total']*100:.1f}%)")
        
        # Results
        total = stats['total']
        if total == 0:
            print("\nERROR: No valid cases found. Check your data format.")
            return []
        
        print(f"\nMEDICAL BERT SIMILARITY RESULTS:")
        print(f"Total cases processed: {total}")
        print(f"High confidence (>0.8): {stats['high_confidence']}/{total} ({stats['high_confidence']/total*100:.1f}%)")
        print(f"Medium confidence (>0.6): {stats['medium_confidence']}/{total} ({stats['medium_confidence']/total*100:.1f}%)")
        print(f"Low confidence (>0.4): {stats['low_confidence']}/{total} ({stats['low_confidence']/total*100:.1f}%)")
        print(f"Very low confidence (≤0.4): {stats['very_low_confidence']}/{total} ({stats['very_low_confidence']/total*100:.1f}%)")
        
        if include_target_evaluation:
            exact_accuracy = stats['exact_matches'] / total
            high_sim_accuracy = stats['high_similarity'] / total
            target_in_options_rate = stats['target_in_options'] / total
            
            print(f"\nTarget Evaluation:")
            print(f"Exact matches: {stats['exact_matches']}/{total} ({exact_accuracy*100:.1f}%)")
            print(f"High similarity (>70%): {stats['high_similarity']}/{total} ({high_sim_accuracy*100:.1f}%)")
            print(f"Target in options: {stats['target_in_options']}/{total} ({target_in_options_rate*100:.1f}%)")
        
        # Analysis by number of options
        option_counts = Counter(r['num_options'] for r in results)
        print(f"\nOptions distribution: {dict(sorted(option_counts.items()))}")
        
        # Performance by option count and enhancement
        for num_opts in sorted(option_counts.keys()):
            if num_opts <= 15:
                subset = [r for r in results if r['num_options'] == num_opts]
                enhanced_subset = [r for r in subset if r['enhanced_available'] > 0]
                high_conf = sum(1 for r in subset if r['confidence_score'] > 0.6)
                avg_conf = np.mean([r['confidence_score'] for r in subset])
                print(f"  {num_opts} options: {high_conf}/{len(subset)} high confidence, avg={avg_conf:.3f}, {len(enhanced_subset)} with enhancements")
        
        # Save results to file
        output_file = "medical_bert_similarity_results.json"
        output_data = {
            "summary": {
                "total_cases": total,
                "high_confidence": stats['high_confidence'],
                "medium_confidence": stats['medium_confidence'],
                "low_confidence": stats['low_confidence'],
                "very_low_confidence": stats['very_low_confidence'],
                "enhanced_matches": stats['enhanced_matches'],
                "text_columns_used": available_text_columns,
                "model_used": str(self.encoder._modules.get('0', 'unknown'))
            },
            "results": results
        }
        
        if include_target_evaluation:
            output_data["summary"].update({
                "exact_matches": stats['exact_matches'],
                "exact_accuracy": stats['exact_matches'] / total,
                "high_similarity": stats['high_similarity'],
                "target_in_options": stats['target_in_options']
            })
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"\nResults saved to: {output_file}")
        
        # Show confidence analysis
        print(f"\nConfidence Analysis:")
        confidence_scores = [r['confidence_score'] for r in results]
        print(f"Average confidence: {np.mean(confidence_scores):.3f}")
        print(f"Median confidence: {np.median(confidence_scores):.3f}")
        print(f"Max confidence: {np.max(confidence_scores):.3f}")
        print(f"Min confidence: {np.min(confidence_scores):.3f}")
        
        # Show enhancement effect
        enhanced_results = [r for r in results if r['enhanced_available'] > 0]
        non_enhanced_results = [r for r in results if r['enhanced_available'] == 0]
        
        if enhanced_results and non_enhanced_results:
            enhanced_avg = np.mean([r['confidence_score'] for r in enhanced_results])
            non_enhanced_avg = np.mean([r['confidence_score'] for r in non_enhanced_results])
            print(f"\nEnhancement Effect:")
            print(f"Enhanced descriptions avg confidence: {enhanced_avg:.3f}")
            print(f"Non-enhanced descriptions avg confidence: {non_enhanced_avg:.3f}")
            print(f"Improvement: {enhanced_avg - non_enhanced_avg:.3f}")
        
        # Show best examples
        print(f"\nTop 5 highest confidence selections:")
        top_results = sorted(results, key=lambda x: x['confidence_score'], reverse=True)[:5]
        for i, result in enumerate(top_results):
            enhanced_note = " [Enhanced]" if result['enhanced_available'] > 0 else ""
            print(f"  {i+1}. Confidence: {result['confidence_score']:.3f}{enhanced_note}")
            print(f"     Clinical: {result['clinical_text'][:80]}...")
            print(f"     Selected: {result['predicted_desc']}")
            print()
        
        return results

def main():
    try:
        selector = MedicalBERTSelector("final_hcup_mappings.csv")
        
        print("Choose evaluation mode:")
        print("1. Pure Medical BERT similarity (no target evaluation)")
        print("2. Medical BERT similarity with target evaluation")
        
        # Run pure similarity test first
        print("\n" + "="*60)
        print("RUNNING MEDICAL BERT SIMILARITY TEST")
        results = selector.run_test(max_samples=1000, include_target_evaluation=False)
        
        # If hcup_primary_description column exists, also run with evaluation
        df = pd.read_csv("textfinal_hcup_categories_FIXEDdischargesplit.csv", low_memory=False)
        if 'hcup_primary_description' in df.columns:
            print("\n" + "="*60)
            print("RUNNING MEDICAL BERT SIMILARITY WITH TARGET EVALUATION")
            results_with_eval = selector.run_test(max_samples=1000, include_target_evaluation=True)
    
    except Exception as e:
        print(f"Error initializing Medical BERT Selector: {e}")
        print("Please check that final_hcup_mappings.csv exists and has the required columns.")

if __name__ == "__main__":
    main()