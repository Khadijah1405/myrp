#!/usr/bin/env python3
"""
Comprehensive Model Testing Script
Test your fine-tuned medical diagnosis model with proper evaluation metrics
"""

import os
import json
import pandas as pd
from datetime import datetime
from typing import List, Dict
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

try:
    from unsloth import FastLanguageModel
    UNSLOTH_OK = True
except Exception as e:
    print("Unsloth not installed:", e)
    UNSLOTH_OK = False

class MedicalModelTester:
    """Comprehensive testing for fine-tuned medical diagnosis model"""
    
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model = None
        self.tokenizer = None
        self.bert_model = SentenceTransformer('all-MiniLM-L6-v2')  # For BERT similarity
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def load_model(self):
        """Load the fine-tuned model"""
        if not UNSLOTH_OK:
            print("Error: Unsloth required")
            return False
        
        print(f"Loading model from: {self.model_path}")
        try:
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=self.model_path,
                max_seq_length=2048,
                dtype=None,
                load_in_4bit=True,
                device_map="auto",
            )
            
            FastLanguageModel.for_inference(self.model)
            self.model.eval()
            torch.set_grad_enabled(False)
            
            print("Model loaded successfully")
            return True
            
        except Exception as e:
            print(f"Failed to load model: {e}")
            return False
    
    def predict(self, clinical_text: str) -> str:
        """Generate prediction"""
        prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are an experienced physician specializing in internal medicine. Analyze the clinical presentation and provide a precise primary diagnosis using standard medical terminology.<|eot_id|><|start_header_id|>user<|end_header_id|>

Based on this clinical presentation, what is the primary diagnosis?

Patient Record:
{clinical_text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""
        
        try:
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
                    max_new_tokens=50,
                    temperature=0.1,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            
            response = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:], 
                skip_special_tokens=True
            ).strip()
            
            # Clean response
            response = response.split('\n')[0].strip()
            return response
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return ""
    
    def evaluate_predictions(self, predictions: List[str], targets: List[str]) -> Dict:
        """Comprehensive evaluation using multiple metrics"""
        
        # 1. Exact Match Accuracy
        exact_matches = sum(1 for pred, target in zip(predictions, targets) 
                           if pred.lower().strip() == target.lower().strip())
        exact_accuracy = exact_matches / len(predictions)
        
        # 2. BERT Similarity (as per your original plan)
        pred_embeddings = self.bert_model.encode(predictions)
        target_embeddings = self.bert_model.encode(targets)
        similarities = np.diag(cosine_similarity(pred_embeddings, target_embeddings))
        
        # Different BERT similarity thresholds
        bert_70 = sum(1 for sim in similarities if sim >= 0.7) / len(similarities)
        bert_60 = sum(1 for sim in similarities if sim >= 0.6) / len(similarities)
        bert_50 = sum(1 for sim in similarities if sim >= 0.5) / len(similarities)
        
        # 3. Partial Match (word overlap)
        partial_matches = 0
        for pred, target in zip(predictions, targets):
            pred_words = set(pred.lower().split())
            target_words = set(target.lower().split())
            if pred_words and target_words:
                overlap = len(pred_words & target_words) / len(pred_words | target_words)
                if overlap >= 0.3:  # 30% word overlap threshold
                    partial_matches += 1
        
        partial_accuracy = partial_matches / len(predictions)
        
        return {
            'exact_accuracy': exact_accuracy,
            'exact_matches': exact_matches,
            'bert_similarity_mean': similarities.mean(),
            'bert_similarity_std': similarities.std(),
            'bert_70_threshold': bert_70,
            'bert_60_threshold': bert_60,
            'bert_50_threshold': bert_50,
            'partial_accuracy': partial_accuracy,
            'partial_matches': partial_matches,
            'total_samples': len(predictions),
            'empty_predictions': sum(1 for pred in predictions if not pred.strip())
        }
    
    def run_comprehensive_test(self, test_data: List[Dict], max_samples: int = 100):
        """Run comprehensive testing"""
        
        print(f"COMPREHENSIVE MODEL TESTING")
        print("=" * 50)
        print(f"Testing on {min(max_samples, len(test_data))} samples")
        
        if not self.load_model():
            return False
        
        predictions = []
        targets = []
        detailed_results = []
        
        test_samples = test_data[:max_samples]
        
        print("\nGenerating predictions...")
        for i, item in enumerate(test_samples):
            prediction = self.predict(item['clinical_text'])
            target = item['target']
            
            predictions.append(prediction)
            targets.append(target)
            
            # Store detailed result
            detailed_results.append({
                'sample_id': i,
                'subject_id': item.get('subject_id'),
                'prediction': prediction,
                'target': target,
                'clinical_preview': item['clinical_text'][:200] + "..."
            })
            
            if (i + 1) % 10 == 0:
                print(f"  Processed {i + 1}/{len(test_samples)}")
        
        # Evaluate
        print("\nCalculating metrics...")
        metrics = self.evaluate_predictions(predictions, targets)
        
        # Print results
        print(f"\nTEST RESULTS:")
        print(f"Total samples: {metrics['total_samples']}")
        print(f"Empty predictions: {metrics['empty_predictions']}")
        print()
        print(f"EXACT MATCH:")
        print(f"  Accuracy: {metrics['exact_accuracy']:.1%} ({metrics['exact_matches']}/{metrics['total_samples']})")
        print()
        print(f"BERT SIMILARITY:")
        print(f"  Mean similarity: {metrics['bert_similarity_mean']:.3f}")
        print(f"  Std deviation: {metrics['bert_similarity_std']:.3f}")
        print(f"  ≥70% threshold: {metrics['bert_70_threshold']:.1%}")
        print(f"  ≥60% threshold: {metrics['bert_60_threshold']:.1%}")
        print(f"  ≥50% threshold: {metrics['bert_50_threshold']:.1%}")
        print()
        print(f"PARTIAL MATCH:")
        print(f"  Accuracy: {metrics['partial_accuracy']:.1%} ({metrics['partial_matches']}/{metrics['total_samples']})")
        
        # Show sample predictions
        print(f"\nSAMPLE PREDICTIONS:")
        print("-" * 80)
        for i, result in enumerate(detailed_results[:10]):
            # Calculate BERT similarity for this sample
            pred_emb = self.bert_model.encode([result['prediction']])
            target_emb = self.bert_model.encode([result['target']])
            similarity = cosine_similarity(pred_emb, target_emb)[0][0]
            
            exact = result['prediction'].lower().strip() == result['target'].lower().strip()
            status = "✓" if exact else f"~{similarity:.2f}" if similarity >= 0.5 else "✗"
            
            print(f"{status} Sample {i+1}:")
            print(f"  Clinical: {result['clinical_preview']}")
            print(f"  Predicted: '{result['prediction']}'")
            print(f"  Target:    '{result['target']}'")
            print()
        
        # Save results
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        results_file = f"test_results_{timestamp}.json"
        
        output_data = {
            'metrics': metrics,
            'detailed_results': detailed_results,
            'test_config': {
                'model_path': self.model_path,
                'test_samples': len(test_samples),
                'test_date': timestamp
            }
        }
        
        with open(results_file, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        print(f"Detailed results saved to: {results_file}")
        
        return True

def main():
    """Main testing function"""
    
    # Configuration
    model_path = "./medical_diagnosis_lora/final_model"
    test_file = "./medical_datasets/val_dataset.json"  # or separate test file
    max_samples = 100
    
    print("MEDICAL DIAGNOSIS MODEL TESTING")
    print(f"Model: {model_path}")
    print(f"Test data: {test_file}")
    print(f"Max samples: {max_samples}")
    
    # Check files exist
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return False
    
    if not os.path.exists(test_file):
        print(f"Error: Test file not found at {test_file}")
        return False
    
    # Load test data
    with open(test_file, 'r') as f:
        test_data = json.load(f)
    
    # Run testing
    tester = MedicalModelTester(model_path)
    success = tester.run_comprehensive_test(test_data, max_samples)
    
    return success

if __name__ == "__main__":
    import torch
    success = main()
    exit(0 if success else 1)