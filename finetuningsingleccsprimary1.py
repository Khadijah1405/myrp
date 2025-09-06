#!/usr/bin/env python3
"""
Fine-tuned Model Inference Runner
Run inference with the optimized fine-tuned model and evaluate performance
"""

import os
import sys
import json
import pandas as pd
from datetime import datetime

# Set environment variables for your specific setup
os.environ["FINETUNED_MODEL"] = "./optimized_medical_ccs_lora/final_model"
os.environ["TEST_CSV"] = "textfinal_hcup_categories_FIXEDsmall.csv"  # or your test file
os.environ["HCUP_MAPPINGS"] = "final_hcup_mappings.csv"

# Import the optimized system (assuming it's in the same directory)
from optimized_medical_ccs_lora import (
    OptimizedFineTunedInference,
    evaluate_optimized_model,
    parse_hcup_descriptions,
    remove_discharge_sections,
    extract_clinical_sections,
    normalize_ccs_label,
    load_official_ccs_taxonomy
)

def run_inference_evaluation(num_samples=100):
    """Run inference evaluation on the fine-tuned model"""
    
    print("RUNNING INFERENCE WITH FINE-TUNED MODEL")
    print("=" * 50)
    
    # Configuration
    model_path = "./optimized_medical_ccs_lora/final_model"
    test_csv = "textfinal_hcup_categories_FIXEDsmall.csv"  # Update with your test file
    hcup_mappings = "final_hcup_mappings.csv"  # Update with your mappings file
    
    # Check if files exist
    if not os.path.exists(model_path):
        print(f"Error: Fine-tuned model not found at {model_path}")
        return False
    
    if not os.path.exists(test_csv):
        print(f"Error: Test CSV not found at {test_csv}")
        return False
        
    if not os.path.exists(hcup_mappings):
        print(f"Error: HCUP mappings not found at {hcup_mappings}")
        return False
    
    try:
        # Initialize inference system
        print(f"Loading fine-tuned model from: {model_path}")
        inference = OptimizedFineTunedInference(model_path, hcup_mappings)
        
        if not inference.load_finetuned_model():
            print("Failed to load fine-tuned model")
            return False
        
        # Run evaluation
        print(f"Running evaluation on {num_samples} samples...")
        results, metrics = evaluate_optimized_model(inference, test_csv, num_samples)
        
        # Display results
        print(f"\n" + "="*60)
        print("FINE-TUNED MODEL EVALUATION RESULTS")
        print("="*60)
        
        print(f"Total samples evaluated: {metrics['total_samples']}")
        print(f"Exact matches: {int(metrics['exact_accuracy'] * metrics['total_samples'])} ({metrics['exact_accuracy']:.1%})")
        print(f"Partial matches: {int(metrics['partial_accuracy'] * metrics['total_samples']) - int(metrics['exact_accuracy'] * metrics['total_samples'])} ({metrics['partial_accuracy'] - metrics['exact_accuracy']:.1%})")
        print(f"Combined accuracy: {metrics['partial_accuracy']:.1%}")
        
        # Show sample results
        print(f"\nSample Results (first 10):")
        print("-" * 60)
        
        for i, result in enumerate(results[:10]):
            status = "✓" if result['exact_match'] else "~" if result['partial_match'] else "✗"
            print(f"{status} Sample {i+1}:")
            print(f"  Clinical: {result['clinical_text_preview']}")
            print(f"  Predicted: {result['prediction']}")
            print(f"  Target(s): {', '.join(result['valid_targets'][:2])}{'...' if len(result['valid_targets']) > 2 else ''}")
            print()
        
        # Save detailed results
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        results_file = f"finetuned_evaluation_results_{timestamp}.json"
        
        detailed_results = {
            'model_path': model_path,
            'test_csv': test_csv,
            'hcup_mappings': hcup_mappings,
            'evaluation_date': timestamp,
            'metrics': metrics,
            'sample_results': results[:50],  # Save first 50 detailed results
            'summary': {
                'total_evaluated': metrics['total_samples'],
                'exact_matches': int(metrics['exact_accuracy'] * metrics['total_samples']),
                'exact_accuracy': metrics['exact_accuracy'],
                'partial_accuracy': metrics['partial_accuracy'],
                'model_type': 'fine_tuned_optimized'
            }
        }
        
        with open(results_file, 'w') as f:
            json.dump(detailed_results, f, indent=2)
        
        print(f"Detailed results saved to: {results_file}")
        
        # Performance analysis
        analyze_performance(results)
        
        return True
        
    except Exception as e:
        print(f"Inference evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def analyze_performance(results):
    """Analyze performance patterns"""
    
    print(f"\nPERFORMANCE ANALYSIS")
    print("-" * 30)
    
    if not results:
        print("No results to analyze")
        return
    
    # Calculate statistics
    total = len(results)
    exact_matches = sum(1 for r in results if r['exact_match'])
    partial_matches = sum(1 for r in results if r['partial_match'] and not r['exact_match'])
    no_matches = total - exact_matches - partial_matches
    
    # Show prediction length distribution
    pred_lengths = [len(r['prediction']) if r['prediction'] else 0 for r in results]
    avg_pred_length = sum(pred_lengths) / len(pred_lengths) if pred_lengths else 0
    
    print(f"Prediction Analysis:")
    print(f"  Average prediction length: {avg_pred_length:.1f} characters")
    print(f"  Empty predictions: {sum(1 for p in pred_lengths if p == 0)}")
    print(f"  Very short predictions (<10 chars): {sum(1 for p in pred_lengths if 0 < p < 10)}")
    
    # Show most common predictions
    predictions = [r['prediction'] for r in results if r['prediction']]
    if predictions:
        from collections import Counter
        common_predictions = Counter(predictions).most_common(5)
        print(f"\nMost common predictions:")
        for pred, count in common_predictions:
            print(f"  '{pred}': {count} times ({count/total:.1%})")
    
    # Analyze failure cases
    failures = [r for r in results if not r['exact_match'] and not r['partial_match']]
    if failures:
        print(f"\nFailure Analysis ({len(failures)} cases):")
        failure_preds = [r['prediction'] for r in failures if r['prediction']]
        if failure_preds:
            common_failures = Counter(failure_preds).most_common(3)
            print(f"  Most common wrong predictions:")
            for pred, count in common_failures:
                print(f"    '{pred}': {count} times")

def quick_test_samples():
    """Quick test on a few samples to verify model is working"""
    
    print("QUICK TEST OF FINE-TUNED MODEL")
    print("=" * 40)
    
    model_path = "./optimized_medical_ccs_lora/final_model"
    hcup_mappings = "final_hcup_mappings.csv"
    
    try:
        inference = OptimizedFineTunedInference(model_path, hcup_mappings)
        
        if not inference.load_finetuned_model():
            print("Failed to load model for quick test")
            return False
        
        # Test cases
        test_cases = [
            {
                "clinical": "Chief Complaint: Chest pain | History of Present Illness: 55-year-old male presents with severe crushing chest pain radiating to left arm, associated with diaphoresis and nausea. Pain started 2 hours ago while at rest.",
                "expected_category": "Acute myocardial infarction"
            },
            {
                "clinical": "Chief Complaint: Shortness of breath | History of Present Illness: 65-year-old female with history of CHF presents with worsening dyspnea on exertion, orthopnea, and bilateral lower extremity edema over past week.",
                "expected_category": "Congestive heart failure; nonhypertensive"
            },
            {
                "clinical": "Chief Complaint: Abdominal pain | History of Present Illness: 35-year-old male presents with severe right lower quadrant pain, nausea, and vomiting. Pain started periumbilical and migrated to RLQ over 12 hours.",
                "expected_category": "Appendicitis and other appendiceal conditions"
            }
        ]
        
        print("Testing model on sample cases:")
        print("-" * 40)
        
        for i, case in enumerate(test_cases, 1):
            prediction = inference.predict(case["clinical"])
            
            print(f"Test {i}:")
            print(f"  Clinical: {case['clinical'][:100]}...")
            print(f"  Predicted: '{prediction}'")
            print(f"  Expected: '{case['expected_category']}'")
            
            # Simple match check
            match = normalize_ccs_label(prediction) == normalize_ccs_label(case['expected_category'])
            partial = normalize_ccs_label(prediction) in normalize_ccs_label(case['expected_category']) or \
                     normalize_ccs_label(case['expected_category']) in normalize_ccs_label(prediction)
            
            status = "✓ Exact" if match else "~ Partial" if partial else "✗ No match"
            print(f"  Result: {status}")
            print()
        
        return True
        
    except Exception as e:
        print(f"Quick test failed: {e}")
        return False

def main():
    """Main execution function"""
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "quick":
            # Quick test
            success = quick_test_samples()
        elif sys.argv[1] == "full":
            # Full evaluation
            num_samples = int(sys.argv[2]) if len(sys.argv) > 2 else 100
            success = run_inference_evaluation(num_samples)
        else:
            print("Usage: python inference_runner.py [quick|full] [num_samples]")
            return False
    else:
        # Default: run full evaluation with 50 samples
        success = run_inference_evaluation(50)
    
    return success

if __name__ == "__main__":
    success = main()
    print(f"\nInference evaluation {'completed successfully' if success else 'failed'}!")
    sys.exit(0 if success else 1)