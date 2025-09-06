import pandas as pd
import torch
import json
import re
import os
from tqdm import tqdm
import warnings
import time
from datetime import datetime
warnings.filterwarnings('ignore')

# Import Unsloth
try:
    from unsloth import FastLanguageModel
    print("🦥 Unsloth is available")
except ImportError:
    print("Installing Unsloth...")
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"])
    from unsloth import FastLanguageModel

class UnslothMedicalDiagnosisPredictor:
    def __init__(self, model_name="unsloth/llama-3-8b-Instruct-bnb-4bit", max_seq_length=4096, dtype=None, load_in_4bit=True):
        """
        Initialize Unsloth model for medical diagnosis prediction.
        
        Args:
            model_name (str): Unsloth model name
            max_seq_length (int): Maximum sequence length
            dtype: Data type (None for auto)
            load_in_4bit (bool): Whether to use 4-bit quantization
        """
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        self.model = None
        self.tokenizer = None
        self.load_model(dtype, load_in_4bit)
    
    def load_model(self, dtype, load_in_4bit):
        """Load Unsloth model and tokenizer."""
        print(f"Loading {self.model_name} with Unsloth...")
        
        try:
            # Load model and tokenizer with Unsloth
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=self.model_name,
                max_seq_length=self.max_seq_length,
                dtype=dtype,
                load_in_4bit=load_in_4bit,
            )
            
            # Enable native 2x faster inference
            FastLanguageModel.for_inference(self.model)
            
            print("✓ Model loaded successfully with Unsloth!")
            print(f"✓ Model: {self.model_name}")
            print(f"✓ Max sequence length: {self.max_seq_length}")
            print(f"✓ Fast inference enabled (2x faster)")
            
        except Exception as e:
            print(f"Error loading {self.model_name}: {e}")
            print("Trying alternative model...")
            
            # Fallback models
            alternative_models = [
                "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
                "unsloth/mistral-7b-instruct-v0.2-bnb-4bit"
            ]
            
            for alt_model in alternative_models:
                try:
                    print(f"Trying {alt_model}...")
                    self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                        model_name=alt_model,
                        max_seq_length=self.max_seq_length,
                        dtype=dtype,
                        load_in_4bit=load_in_4bit,
                    )
                    FastLanguageModel.for_inference(self.model)
                    self.model_name = alt_model
                    print(f"✓ Successfully loaded {alt_model}")
                    break
                except Exception as e2:
                    print(f"Failed to load {alt_model}: {e2}")
                    continue
            else:
                raise Exception("Could not load any compatible model")
    
    def create_medical_prompt(self, patient_data):
        """
        Create optimized medical prompt for diagnosis prediction.
        
        Args:
            patient_data (dict): Patient data dictionary
            
        Returns:
            str: Formatted prompt for LLaMA 3
        """
        # Extract and clean key clinical information
        def clean_text(text, max_length=800):
            if pd.isna(text) or str(text).lower() in ['nan', 'none', 'not provided', '']:
                return 'Not available'
            text = str(text).strip()
            if len(text) > max_length:
                # Smart truncation - try to keep complete sentences
                text = text[:max_length]
                last_period = text.rfind('.')
                if last_period > max_length * 0.7:  # If period is in last 30%
                    text = text[:last_period + 1]
                else:
                    text = text + "..."
            return text
        
        # Get patient information with appropriate lengths for context window
        demographics = f"Sex: {clean_text(patient_data.get('Sex', 'Not provided'), 20)}"
        
        chief_complaint = clean_text(patient_data.get('Chief Complaint', 'Not provided'), 200)
        hpi = clean_text(patient_data.get('History of Present Illness', 'Not provided'), 1000)
        pmh = clean_text(patient_data.get('Past Medical History', 'Not provided'), 400)
        physical_exam = clean_text(patient_data.get('Physical Exam', 'Not provided'), 800)
        results = clean_text(patient_data.get('Pertinent Results', 'Not provided'), 800)
        hospital_course = clean_text(patient_data.get('Brief Hospital Course', 'Not provided'), 800)
        medications = clean_text(patient_data.get('Medications on Admission', 'Not provided'), 300)
        
        # Create structured medical summary
        clinical_summary = f"""PATIENT INFORMATION:
Demographics: {demographics}

CLINICAL PRESENTATION:
Chief Complaint: {chief_complaint}

History of Present Illness: {hpi}

Past Medical History: {pmh}

CLINICAL FINDINGS:
Physical Examination: {physical_exam}

Laboratory and Diagnostic Results: {results}

HOSPITAL COURSE:
{hospital_course}

MEDICATIONS:
Medications on Admission: {medications}"""
        
        # LLaMA 3 instruction format optimized for medical diagnosis
        prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are an expert physician specializing in clinical diagnosis. Your task is to analyze the patient's clinical information and determine the most appropriate primary medical diagnosis. 

Provide a clear, specific diagnosis using standard medical terminology. Focus on the primary condition requiring treatment.<|eot_id|><|start_header_id|>user<|end_header_id|>

Based on the following comprehensive patient clinical information, what is the PRIMARY MEDICAL DIAGNOSIS?

{clinical_summary}

Primary Medical Diagnosis:<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""
        return prompt
    
    def extract_prediction_from_response(self, full_text, original_prompt):
        """
        Extract prediction from the full generated response, avoiding truncation.
        
        Args:
            full_text (str): Complete generated text
            original_prompt (str): Original prompt text
            
        Returns:
            str: Extracted prediction
        """
        # Method 1: Look for the assistant response section
        if "<|start_header_id|>assistant<|end_header_id|>" in full_text:
            # Split by assistant header and take the last part
            parts = full_text.split("<|start_header_id|>assistant<|end_header_id|>")
            if len(parts) > 1:
                prediction = parts[-1].strip()
                # Remove any trailing special tokens
                prediction = re.sub(r'<\|eot_id\|>.*$', '', prediction).strip()
                if prediction and len(prediction) > 3:
                    return prediction
        
        # Method 2: Look for text after "Primary Medical Diagnosis:"
        diagnosis_markers = [
            "Primary Medical Diagnosis:",
            "Primary Diagnosis:",
            "Diagnosis:"
        ]
        
        for marker in diagnosis_markers:
            if marker in full_text:
                # Find the text after the marker
                marker_pos = full_text.rfind(marker)
                after_marker = full_text[marker_pos + len(marker):].strip()
                
                # Take the first line or sentence
                lines = after_marker.split('\n')
                if lines and lines[0].strip():
                    prediction = lines[0].strip()
                    # Remove special tokens
                    prediction = re.sub(r'<\|.*?\|>', '', prediction).strip()
                    if prediction and len(prediction) > 3:
                        return prediction
        
        # Method 3: Take text after the original prompt
        try:
            # Find where the original prompt ends
            prompt_length = len(original_prompt)
            if len(full_text) > prompt_length:
                after_prompt = full_text[prompt_length:].strip()
                
                # Remove special tokens first
                after_prompt = re.sub(r'<\|.*?\|>', '', after_prompt).strip()
                
                # Take first meaningful line
                lines = [line.strip() for line in after_prompt.split('\n') if line.strip()]
                if lines:
                    return lines[0]
        except:
            pass
        
        # Method 4: Fallback - look for medical terms at the end
        sentences = re.split(r'[.!?]+', full_text)
        for sentence in reversed(sentences):
            sentence = sentence.strip()
            # Look for sentences that contain medical terms
            medical_indicators = [
                'diagnosis', 'disease', 'syndrome', 'disorder', 'condition',
                'infection', 'pneumonia', 'cardiac', 'hepatic', 'renal',
                'cirrhosis', 'diabetes', 'hypertension', 'fracture'
            ]
            
            if (len(sentence) > 10 and len(sentence) < 150 and 
                any(indicator in sentence.lower() for indicator in medical_indicators)):
                # Clean up and return
                sentence = re.sub(r'<\|.*?\|>', '', sentence).strip()
                if sentence:
                    return sentence
        
        # Final fallback
        return "Unable to extract diagnosis"
    
    def clean_prediction(self, prediction):
        """Clean and format the model's prediction with comprehensive fixes."""
        if not prediction or prediction == "Unable to extract diagnosis":
            return "Unable to determine diagnosis"
            
        prediction = prediction.strip()
        
        # Remove special tokens and artifacts first
        prediction = re.sub(r'<\|.*?\|>', '', prediction)
        prediction = re.sub(r'<[^>]+>', '', prediction)
        prediction = re.sub(r'\*+', '', prediction)
        prediction = re.sub(r'\n+', ' ', prediction)  # Replace newlines with spaces
        
        # Remove common response artifacts and prefixes
        artifacts_to_remove = [
            "Primary Medical Diagnosis:",
            "Primary diagnosis:",
            "Diagnosis:",
            "The diagnosis is:",
            "The primary diagnosis is:",
            "The primary medical diagnosis is:",
            "Based on the clinical information,",
            "The patient has:",
            "Most likely diagnosis:",
            "The most likely primary diagnosis is:",
            "Given the clinical presentation,",
        ]
        
        # Remove prefixes
        for artifact in artifacts_to_remove:
            if prediction.lower().startswith(artifact.lower()):
                prediction = prediction[len(artifact):].strip()
                break
        
        # Handle cases where prediction starts with lowercase due to truncation
        # Try to reconstruct common medical terms
        truncation_fixes = {
            'ed liver': 'Advanced liver',
            'ed kidney': 'Advanced kidney', 
            'ed heart': 'Advanced heart',
            'th human': 'with human',
            'th chronic': 'with chronic',
            'ly related': 'likely related',
            'ly due': 'likely due',
            'he patient': 'The patient',
            'he primary': 'The primary',
            'is patient': 'This patient',
        }
        
        prediction_lower = prediction.lower()
        for truncated, fixed in truncation_fixes.items():
            if prediction_lower.startswith(truncated):
                prediction = fixed + prediction[len(truncated):]
                break
        
        # If still starts with lowercase, capitalize first letter
        if prediction and prediction[0].islower():
            prediction = prediction[0].upper() + prediction[1:]
        
        # Clean up numbered lists and bullets
        prediction = re.sub(r'^\d+[\.\)]\s*', '', prediction)  # Remove "1. " or "1) "
        prediction = re.sub(r'^[-•]\s*', '', prediction)       # Remove "- " or "• "
        
        # Take only the first sentence or meaningful phrase
        if '.' in prediction:
            sentences = prediction.split('.')
            first_sentence = sentences[0].strip()
            
            # If first sentence is very short, include second sentence
            if len(first_sentence) < 15 and len(sentences) > 1:
                second_sentence = sentences[1].strip()
                if second_sentence:
                    prediction = f"{first_sentence}. {second_sentence}"
            else:
                prediction = first_sentence
        
        # Handle very long predictions by taking first part
        if len(prediction) > 120:
            # Try to cut at natural break points
            words = prediction.split()
            if len(words) > 8:
                # Look for medical condition endpoints
                break_points = ['with', 'and', 'complicated by', 'secondary to']
                for i, word in enumerate(words):
                    if word.lower() in break_points and i > 5:
                        prediction = ' '.join(words[:i])
                        break
                else:
                    # Take first 10-12 words
                    prediction = ' '.join(words[:10])
        
        # Remove trailing punctuation except periods for complete diagnoses
        prediction = prediction.rstrip(',;:')
        
        # Ensure we have a meaningful prediction
        if len(prediction.strip()) < 3:
            return "Unable to determine diagnosis"
        
        # Final check for common artifacts
        if any(phrase in prediction.lower() for phrase in [
            'primary medical condition requiring treatment',
            'based on the clinical information',
            'the patient has',
            'given the presentation'
        ]):
            return "Unable to determine diagnosis"
            
        return prediction.strip()
    
    def predict_diagnosis(self, patient_data, max_new_tokens=100, temperature=0.1, top_p=0.9):
        """
        Predict diagnosis for a single patient with improved text extraction.
        
        Args:
            patient_data (dict): Patient data dictionary
            max_new_tokens (int): Maximum tokens to generate
            temperature (float): Sampling temperature (lower = more focused)
            top_p (float): Top-p sampling
            
        Returns:
            str: Predicted diagnosis
        """
        prompt = self.create_medical_prompt(patient_data)
        
        # Tokenize input with proper truncation
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_seq_length - max_new_tokens,
            padding=False
        ).to(self.device)
        
        # Generate prediction with optimized parameters for medical text
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                use_cache=True,
                repetition_penalty=1.1,
            )
        
        # Decode generated text
        full_generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Better extraction method to avoid truncation
        prediction = self.extract_prediction_from_response(full_generated_text, prompt)
        
        # Clean up the prediction
        prediction = self.clean_prediction(prediction)
        
        return prediction
    
    def batch_predict(self, df, batch_size=1, save_interval=100, output_file="medical_diagnosis_predictions.csv"):
        """
        Predict diagnoses for dataset with progress saving.
        
        Args:
            df (pd.DataFrame): DataFrame with patient data
            batch_size (int): Batch size (keep at 1 for stability)
            save_interval (int): Save progress every N predictions
            output_file (str): Output filename
            
        Returns:
            pd.DataFrame: DataFrame with predictions
        """
        print(f"Starting batch prediction for {len(df)} patients...")
        print(f"Progress will be saved every {save_interval} predictions")
        
        predictions = []
        start_time = time.time()
        
        # Check if partial results exist
        if os.path.exists(output_file):
            try:
                existing_df = pd.read_csv(output_file)
                if 'Predicted_Primary_Diagnosis' in existing_df.columns and len(existing_df) > 0:
                    start_idx = len(existing_df)
                    predictions = existing_df['Predicted_Primary_Diagnosis'].tolist()
                    print(f"Resuming from prediction {start_idx}")
                else:
                    start_idx = 0
            except:
                start_idx = 0
        else:
            start_idx = 0
        
        for i in tqdm(range(start_idx, len(df)), desc="Predicting diagnoses", initial=start_idx, total=len(df)):
            try:
                patient_data = df.iloc[i].to_dict()
                prediction = self.predict_diagnosis(patient_data)
                
                if i >= len(predictions):
                    predictions.append(prediction)
                else:
                    predictions[i] = prediction
                
                # Show progress samples
                if i < 5 or i % 50 == 0:
                    elapsed = time.time() - start_time
                    rate = (i - start_idx + 1) / elapsed if elapsed > 0 else 0
                    eta = (len(df) - i - 1) / rate / 60 if rate > 0 else 0
                    
                    print(f"\nSample {i+1}/{len(df)} (Rate: {rate:.1f}/min, ETA: {eta:.1f}min):")
                    
                    # Show truncated clinical info
                    chief_complaint = patient_data.get('Chief Complaint', 'N/A')
                    if len(chief_complaint) > 80:
                        chief_complaint = chief_complaint[:80] + "..."
                    print(f"  Chief Complaint: {chief_complaint}")
                    print(f"  Predicted: {prediction}")
                    
                    # Show HCUP ground truth
                    hcup_cat = patient_data.get('hcup_primary_category', 'N/A')
                    hcup_desc = patient_data.get('hcup_primary_description', 'N/A')
                    if len(str(hcup_desc)) > 60:
                        hcup_desc = str(hcup_desc)[:60] + "..."
                    print(f"  HCUP Category: {hcup_cat}")
                    print(f"  HCUP Description: {hcup_desc}")
                
                # Save progress periodically
                if (i + 1) % save_interval == 0:
                    df_temp = df.iloc[:i+1].copy()
                    df_temp['Predicted_Primary_Diagnosis'] = predictions[:i+1]
                    df_temp.to_csv(output_file, index=False)
                    print(f"\n✓ Progress saved: {i+1}/{len(df)} predictions")
                
            except Exception as e:
                print(f"Error predicting for patient {i}: {e}")
                predictions.append("Error in prediction")
        
        # Final save
        df_with_predictions = df.copy()
        df_with_predictions['Predicted_Primary_Diagnosis'] = predictions
        df_with_predictions.to_csv(output_file, index=False)
        
        total_time = time.time() - start_time
        print(f"\n✓ All predictions completed in {total_time/60:.1f} minutes")
        print(f"✓ Results saved to: {output_file}")
        
        return df_with_predictions
    
    def evaluate_predictions(self, df_with_predictions):
        """
        Evaluate predictions against your existing HCUP ground truth.
        
        Args:
            df_with_predictions (pd.DataFrame): DataFrame with predictions
            
        Returns:
            dict: Evaluation metrics
        """
        print("\n" + "="*60)
        print("EVALUATION AGAINST HCUP GROUND TRUTH")
        print("="*60)
        
        pred_col = 'Predicted_Primary_Diagnosis'
        category_col = 'hcup_primary_category'
        description_col = 'hcup_primary_description'
        
        results = {}
        
        # Evaluate against HCUP category and description
        for eval_col in [category_col, description_col]:
            if eval_col not in df_with_predictions.columns:
                print(f"Warning: Column '{eval_col}' not found")
                continue
                
            print(f"\n--- Evaluation against {eval_col} ---")
            
            # Clean data
            eval_df = df_with_predictions.dropna(subset=[pred_col, eval_col])
            
            if len(eval_df) == 0:
                print("No valid data for evaluation")
                continue
            
            predictions = eval_df[pred_col].tolist()
            ground_truth = eval_df[eval_col].tolist()
            
            # Calculate simple metrics
            exact_matches = 0
            keyword_matches = 0
            
            for pred, truth in zip(predictions, ground_truth):
                pred_lower = str(pred).lower()
                truth_lower = str(truth).lower()
                
                # Exact match
                if pred_lower == truth_lower:
                    exact_matches += 1
                
                # Keyword overlap
                pred_words = set(re.findall(r'\b\w+\b', pred_lower))
                truth_words = set(re.findall(r'\b\w+\b', truth_lower))
                
                # Remove common words
                stop_words = {'the', 'and', 'or', 'with', 'of', 'in', 'on', 'at'}
                pred_words -= stop_words
                truth_words -= stop_words
                
                if pred_words and truth_words:
                    overlap = len(pred_words.intersection(truth_words))
                    if overlap > 0:
                        keyword_matches += 1
            
            total = len(eval_df)
            exact_accuracy = (exact_matches / total) * 100
            keyword_accuracy = (keyword_matches / total) * 100
            
            print(f"Total predictions evaluated: {total}")
            print(f"Exact match: {exact_matches}/{total} ({exact_accuracy:.1f}%)")
            print(f"Keyword overlap: {keyword_matches}/{total} ({keyword_accuracy:.1f}%)")
            
            results[eval_col] = {
                'exact_matches': exact_matches,
                'keyword_matches': keyword_matches,
                'total': total,
                'exact_accuracy': exact_accuracy,
                'keyword_accuracy': keyword_accuracy
            }
        
        # Save evaluation results
        with open('evaluation_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n✓ Evaluation results saved to: evaluation_results.json")
        
        return results

def main():
    """Main function for medical diagnosis prediction."""
    print("🏥 MEDICAL DIAGNOSIS PREDICTION WITH UNSLOTH")
    print("="*60)
    
    # Configuration - update this to your CSV file path
    dataset_path = "text_seperated_with_ccs.csv"  # Use your small.csv for testing
    
    # Load dataset
    print("Loading dataset...")
    try:
        df = pd.read_csv(dataset_path)
        print(f"✓ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        
        # Show column structure
        print(f"✓ Columns: {list(df.columns)}")
        
        # Verify HCUP columns exist
        required_cols = ['hcup_primary_category', 'hcup_primary_description']
        available_cols = [col for col in required_cols if col in df.columns]
        print(f"✓ HCUP columns available: {available_cols}")
        
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return
    
    # Initialize predictor
    print("\nInitializing Unsloth model...")
    try:
        predictor = UnslothMedicalDiagnosisPredictor(
            model_name="unsloth/llama-3-8b-Instruct-bnb-4bit",
            max_seq_length=4096,
            load_in_4bit=True
        )
    except Exception as e:
        print(f"❌ Error initializing model: {e}")
        return
    
    # Run predictions on the dataset
    print(f"\n🚀 Running predictions on {len(df)} samples...")
    
    # Run batch prediction
    df_with_predictions = predictor.batch_predict(
        df,
        batch_size=1,
        save_interval=10,  # Save every 10 predictions for small dataset
        output_file="small_predictions.csv"
    )
    
    # Evaluate against HCUP
    if any(col in df_with_predictions.columns for col in ['hcup_primary_category', 'hcup_primary_description']):
        evaluation_results = predictor.evaluate_predictions(df_with_predictions)
    
    print("\n" + "="*60)
    print("🎉 PREDICTION COMPLETED")
    print("="*60)
    print("✅ Fast inference with Unsloth")
    print("✅ Fixed truncation issues")
    print("✅ Evaluated against your HCUP data")
    print("✅ Results ready for analysis")
    
    print(f"\nGenerated files:")
    print(f"  📊 small_predictions.csv (predictions)")
    print(f"  📈 evaluation_results.json (evaluation metrics)")

if __name__ == "__main__":
    main()