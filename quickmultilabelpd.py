#!/usr/bin/env python3
"""
BERT Similarity CCS Selector
- Uses clinical text from multiple columns and hcup_all_descriptions
- Normalizes text and uses BERT embeddings
- Selects best CCS description via cosine similarity
- Saves results to output file
"""

import os
import re
import json
import pandas as pd
import numpy as np
from collections import Counter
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

class BERTSimilaritySelector:
    """BERT-based similarity selector for CCS descriptions"""
    
    def __init__(self):
        print("Loading BERT model for similarity matching...")
        # Use a general model that works well for semantic similarity
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2")
        print("BERT model loaded successfully")
    
    def compute_similarity(self, primary_diagnosis: str, ccs_descriptions: List[str]) -> Tuple[str, float, List[float]]:
        """
        Compute similarity between primary diagnosis and CCS descriptions
        Returns: (best_description, best_score, all_scores)
        """
        if not primary_diagnosis or not ccs_descriptions:
            return "", 0.0, []
        
        # Normalize texts
        normalized_diagnosis = normalize_text(primary_diagnosis)
        normalized_descriptions = [normalize_text(desc) for desc in ccs_descriptions]
        
        # Compute embeddings
        diagnosis_embedding = self.encoder.encode([normalized_diagnosis], normalize_embeddings=True)
        description_embeddings = self.encoder.encode(normalized_descriptions, normalize_embeddings=True)
        
        # Compute cosine similarities
        similarities = cosine_similarity(diagnosis_embedding, description_embeddings).flatten()
        
        # Find best match
        best_idx = np.argmax(similarities)
        best_description = ccs_descriptions[best_idx]
        best_score = similarities[best_idx]
        
        return best_description, best_score, similarities.tolist()
    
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
    
    def run_test(self, max_samples: int = 500, include_target_evaluation: bool = False):
        """Run BERT similarity test with clinical text"""
        
        print("BERT SIMILARITY CCS SELECTOR TEST")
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
        required_columns = ['hcup_all_descriptions'] + text_columns
        if include_target_evaluation:
            required_columns.append('hcup_primary_description')
            
        missing_columns = [col for col in required_columns if col not in df.columns]
        available_text_columns = [col for col in text_columns if col in df.columns]
        
        if 'hcup_all_descriptions' not in df.columns:
            print(f"ERROR: Missing required column: hcup_all_descriptions")
            return []
        
        if not available_text_columns:
            print(f"ERROR: None of the text columns found: {text_columns}")
            return []
        
        print(f"Using text columns: {available_text_columns}")
        
        results = []
        stats = {
            'total': 0,
            'high_confidence': 0,
            'medium_confidence': 0, 
            'low_confidence': 0,
            'very_low_confidence': 0,
            'skipped_missing_data': 0,
            'skipped_no_clinical_text': 0,
            'skipped_no_options': 0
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
            
            # Get BERT similarity selection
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
                "confidence_score": float(confidence_score),  # Convert numpy float to Python float
                "ccs_options": ccs_options,
                "num_options": len(ccs_options),
                "all_similarity_scores": [float(score) for score in all_scores]  # Convert numpy array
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
                print(f"Sample {len(results)-1}:")
                print(f"  Clinical: {clinical_text[:80]}...")
                print(f"  Options ({len(ccs_options)}): {[opt[:25]+'...' for opt in ccs_options[:3]]}...")
                print(f"  Selected: {predicted_desc}")
                print(f"  Confidence: {confidence_score:.3f}")
                if include_target_evaluation and 'target_desc' in result:
                    print(f"  Target: {result['target_desc']}")
                    print(f"  Match: {result.get('exact_match', False)}")
                print()
            
            # Progress
            if len(results) % 100 == 0:
                conf_symbol = "HIGH" if confidence_score > 0.8 else "MED" if confidence_score > 0.6 else "LOW" if confidence_score > 0.4 else "VLOW"
                print(f"[{len(results):3d}/{max_samples:3d}] {conf_symbol} conf={confidence_score:.3f} ({len(ccs_options)} options)")
        
        # Print debug stats
        print(f"\nProcessing Summary:")
        print(f"Rows processed: {idx + 1}")
        print(f"Skipped - missing hcup data: {stats['skipped_missing_data']}")
        print(f"Skipped - no clinical text: {stats['skipped_no_clinical_text']}")
        print(f"Skipped - no options: {stats['skipped_no_options']}")
        print(f"Valid cases: {stats['total']}")
        
        # Results
        total = stats['total']
        if total == 0:
            print("\nERROR: No valid cases found. Check your data format.")
            return []
        
        print(f"\nBERT SIMILARITY RESULTS:")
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
        
        # Performance by option count
        for num_opts in sorted(option_counts.keys()):
            if num_opts <= 15:
                subset = [r for r in results if r['num_options'] == num_opts]
                high_conf = sum(1 for r in subset if r['confidence_score'] > 0.6)
                avg_conf = np.mean([r['confidence_score'] for r in subset])
                print(f"  {num_opts} options: {high_conf}/{len(subset)} high confidence, avg={avg_conf:.3f}")
        
        # Save results to file
        output_file = "bert_similarity_results.json"
        output_data = {
            "summary": {
                "total_cases": total,
                "high_confidence": stats['high_confidence'],
                "medium_confidence": stats['medium_confidence'],
                "low_confidence": stats['low_confidence'],
                "very_low_confidence": stats['very_low_confidence'],
                "text_columns_used": available_text_columns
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
        
        # Show some low vs high confidence examples
        print(f"\nLow confidence examples (bottom 3):")
        low_results = sorted(results, key=lambda x: x['confidence_score'])[:3]
        for i, result in enumerate(low_results):
            print(f"  {i+1}. Confidence: {result['confidence_score']:.3f}")
            print(f"     Clinical: {result['clinical_text'][:80]}...")
            print(f"     Options: {[opt[:20]+'...' for opt in result['ccs_options'][:3]]}")
            print(f"     Selected: {result['predicted_desc']}")
            print()
        
        # Show best examples
        print(f"\nTop 5 highest confidence selections:")
        top_results = sorted(results, key=lambda x: x['confidence_score'], reverse=True)[:5]
        for i, result in enumerate(top_results):
            print(f"  {i+1}. Confidence: {result['confidence_score']:.3f}")
            print(f"     Clinical: {result['clinical_text'][:80]}...")
            print(f"     Selected: {result['predicted_desc']}")
            print()
        
        return results

def main():
    selector = BERTSimilaritySelector()
    
    print("Choose evaluation mode:")
    print("1. Pure BERT similarity (no target evaluation)")
    print("2. BERT similarity with target evaluation")
    
    # Run pure similarity test first
    print("\n" + "="*60)
    print("RUNNING PURE BERT SIMILARITY TEST")
    results = selector.run_test(max_samples=500, include_target_evaluation=False)
    
    # If hcup_primary_description column exists, also run with evaluation
    df = pd.read_csv("textfinal_hcup_categories_FIXEDdischargesplit.csv", low_memory=False)
    if 'hcup_primary_description' in df.columns:
        print("\n" + "="*60)
        print("RUNNING BERT SIMILARITY WITH TARGET EVALUATION")
        results_with_eval = selector.run_test(max_samples=500, include_target_evaluation=True)

if __name__ == "__main__":
    main()
