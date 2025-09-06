#!/usr/bin/env python3
"""
Focused LoRA Fine-tuning for Medical Diagnosis Prediction
Simple, direct approach focused on your goal: predict CCS diagnoses from clinical text
"""

import os
import json
import pandas as pd
import torch
from datetime import datetime
from typing import List, Dict
from torch.utils.data import Dataset
from transformers import TrainingArguments, Trainer
import wandb

try:
    from unsloth import FastLanguageModel, is_bfloat16_supported
    UNSLOTH_OK = True
except Exception as e:
    print("Unsloth not installed:", e)
    UNSLOTH_OK = False

try:
    from trl import SFTTrainer
    TRL_OK = True
except Exception as e:
    print("TRL not available:", e)
    TRL_OK = False

# ========================================================================================
# SIMPLE DATASET CLASS
# ========================================================================================

class MedicalDiagnosisDataset(Dataset):
    """Simple dataset for medical diagnosis fine-tuning"""
    
    def __init__(self, data_items: List[Dict], tokenizer, max_length: int = 2048):
        self.data_items = data_items
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data_items)
    
    def __getitem__(self, idx):
        item = self.data_items[idx]
        
        # Use the pre-formatted QA text
        text = item['qa_format']
        
        # Tokenize
        try:
            encoding = self.tokenizer(
                text,
                truncation=True,
                max_length=self.max_length,
                padding="max_length",
                return_tensors="pt"
            )
            
            return {
                'input_ids': encoding['input_ids'].squeeze(),
                'attention_mask': encoding['attention_mask'].squeeze(),
                'labels': encoding['input_ids'].squeeze()
            }
        except Exception as e:
            print(f"Tokenization error for item {idx}: {e}")
            # Return dummy encoding
            dummy_text = "Error in tokenization"
            encoding = self.tokenizer(
                dummy_text,
                truncation=True,
                max_length=self.max_length,
                padding="max_length",
                return_tensors="pt"
            )
            return {
                'input_ids': encoding['input_ids'].squeeze(),
                'attention_mask': encoding['attention_mask'].squeeze(),
                'labels': encoding['input_ids'].squeeze()
            }

# ========================================================================================
# FOCUSED FINE-TUNER CLASS
# ========================================================================================

class FocusedMedicalFineTuner:
    """Focused LoRA fine-tuning for medical diagnosis prediction"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print(f"Focused Medical Fine-tuner initialized")
        print(f"Device: {self.device}")
        
        # Initialize wandb if configured
        if config.get('use_wandb', False):
            wandb.init(
                project=config.get('wandb_project', 'medical-diagnosis-finetuning'),
                name=config.get('run_name', f"med-diag-{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
                config=config
            )
    
    def load_base_model(self):
        """Load base model with LoRA configuration"""
        if not UNSLOTH_OK:
            print("Error: Unsloth required for LoRA fine-tuning")
            return False
        
        print("Loading base model with LoRA...")
        try:
            model_name = self.config.get('base_model', "unsloth/llama-3-8b-bnb-4bit")
            
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_name,
                max_seq_length=self.config.get('max_seq_length', 2048),
                dtype=None,
                load_in_4bit=True,
                device_map="auto",
            )
            
            # LoRA configuration
            self.model = FastLanguageModel.get_peft_model(
                self.model,
                r=self.config.get('lora_r', 16),
                target_modules=self.config.get('lora_target_modules', [
                    "q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"
                ]),
                lora_alpha=self.config.get('lora_alpha', 16),
                lora_dropout=self.config.get('lora_dropout', 0.05),
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=42,
                use_rslora=False,
                loftq_config=None,
            )
            
            # Configure tokenizer
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            
            self.tokenizer.padding_side = "right"
            
            print(f"Model loaded successfully with LoRA")
            print(f"Trainable parameters: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")
            return True
            
        except Exception as e:
            print(f"Model loading failed: {e}")
            return False
    
    def load_datasets(self, train_file: str, val_file: str):
        """Load training and validation datasets"""
        print(f"Loading datasets...")
        print(f"  Training: {train_file}")
        print(f"  Validation: {val_file}")
        
        try:
            with open(train_file, 'r') as f:
                train_data = json.load(f)
            
            with open(val_file, 'r') as f:
                val_data = json.load(f)
            
            print(f"Loaded {len(train_data)} training samples")
            print(f"Loaded {len(val_data)} validation samples")
            
            # Create datasets
            max_length = self.config.get('max_seq_length', 2048)
            train_dataset = MedicalDiagnosisDataset(train_data, self.tokenizer, max_length)
            val_dataset = MedicalDiagnosisDataset(val_data, self.tokenizer, max_length)
            
            return train_dataset, val_dataset
            
        except Exception as e:
            print(f"Dataset loading failed: {e}")
            return None, None
    
    def fine_tune(self, train_dataset: Dataset, val_dataset: Dataset):
        """Fine-tune with focused configuration"""
        print("Starting focused fine-tuning...")
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=self.config.get('output_dir', './medical_diagnosis_lora'),
            num_train_epochs=self.config.get('num_epochs', 5),
            per_device_train_batch_size=self.config.get('batch_size', 2),
            per_device_eval_batch_size=self.config.get('eval_batch_size', 4),
            gradient_accumulation_steps=self.config.get('gradient_accumulation_steps', 4),
            learning_rate=self.config.get('learning_rate', 2e-4),
            weight_decay=self.config.get('weight_decay', 0.01),
            logging_steps=self.config.get('logging_steps', 10),
            eval_strategy="steps",
            eval_steps=self.config.get('eval_steps', 100),
            save_steps=self.config.get('save_steps', 200),
            save_total_limit=self.config.get('save_total_limit', 3),
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            warmup_steps=self.config.get('warmup_steps', 100),
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            dataloader_pin_memory=False,
            remove_unused_columns=False,
            report_to=["wandb"] if self.config.get('use_wandb', False) else [],
            max_grad_norm=1.0,
            lr_scheduler_type="cosine",
        )
        
        if TRL_OK:
            trainer = SFTTrainer(
                model=self.model,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
                tokenizer=self.tokenizer,
                args=training_args,
                packing=False,
                max_seq_length=self.config.get('max_seq_length', 2048),
            )
        else:
            trainer = Trainer(
                model=self.model,
                args=training_args,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
                tokenizer=self.tokenizer,
            )
        
        # Start training
        try:
            trainer.train()
        except Exception as e:
            print(f"Training failed: {e}")
            return None
        
        # Save final model
        final_output_dir = os.path.join(self.config.get('output_dir', './medical_diagnosis_lora'), 'final_model')
        trainer.save_model(final_output_dir)
        self.tokenizer.save_pretrained(final_output_dir)
        
        print(f"Fine-tuning completed. Model saved to: {final_output_dir}")
        return trainer
    
    def run_full_pipeline(self, train_file: str, val_file: str):
        """Run complete fine-tuning pipeline"""
        print("FOCUSED MEDICAL DIAGNOSIS FINE-TUNING PIPELINE")
        print("=" * 60)
        
        # Load base model
        if not self.load_base_model():
            print("Failed to load base model")
            return False
        
        # Load datasets
        train_dataset, val_dataset = self.load_datasets(train_file, val_file)
        if train_dataset is None or val_dataset is None:
            print("Failed to load datasets")
            return False
        
        # Fine-tune
        trainer = self.fine_tune(train_dataset, val_dataset)
        
        if trainer is None:
            print("Fine-tuning failed!")
            return False
        
        print("Focused fine-tuning pipeline completed successfully!")
        return True

# ========================================================================================
# INFERENCE CLASS
# ========================================================================================

class FocusedMedicalInference:
    """Simple inference using fine-tuned model"""
    
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def load_finetuned_model(self):
        """Load the fine-tuned model"""
        if not UNSLOTH_OK:
            print("Error: Unsloth required")
            return False
        
        print(f"Loading fine-tuned model from: {self.model_path}")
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
            
            print("Fine-tuned model loaded successfully")
            return True
            
        except Exception as e:
            print(f"Failed to load fine-tuned model: {e}")
            return False
    
    def predict(self, clinical_text: str) -> str:
        """Generate prediction using fine-tuned model"""
        if not self.model:
            return ""
        
        # Create inference prompt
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
            
            # Clean up response
            response = response.split('\n')[0].strip()  # Take first line
            return response
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return ""

# ========================================================================================
# MAIN FUNCTIONS
# ========================================================================================

def main_finetune():
    """Main function for fine-tuning"""
    
    config = {
        # Model configuration
        'base_model': "unsloth/llama-3-8b-bnb-4bit",
        'max_seq_length': 2048,
        
        # LoRA configuration
        'lora_r': 16,
        'lora_alpha': 16,
        'lora_dropout': 0.05,
        'lora_target_modules': ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        
        # Training configuration
        'num_epochs': 5,  # Increased for medical domain and LoRA
        'batch_size': 2,
        'eval_batch_size': 4,
        'gradient_accumulation_steps': 4,
        'learning_rate': 2e-4,
        'weight_decay': 0.01,
        'warmup_steps': 100,
        
        # Logging and saving
        'output_dir': './medical_diagnosis_lora',
        'logging_steps': 10,
        'eval_steps': 100,
        'save_steps': 200,
        'save_total_limit': 3,
        
        # Wandb (optional)
        'use_wandb': False,
        'wandb_project': 'medical-diagnosis-finetuning',
        'run_name': f"med-diag-{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        
        # Dataset files (update these paths)
        'train_file': './medical_datasets/train_dataset.json',
        'val_file': './medical_datasets/val_dataset.json'
    }
    
    print("FOCUSED MEDICAL DIAGNOSIS FINE-TUNING")
    print("Configuration:", json.dumps(config, indent=2))
    
    try:
        finetuner = FocusedMedicalFineTuner(config)
        success = finetuner.run_full_pipeline(config['train_file'], config['val_file'])
        return success
        
    except Exception as e:
        print(f"Fine-tuning failed: {e}")
        return False

def main_inference():
    """Main function for inference with fine-tuned model"""
    
    model_path = "./medical_diagnosis_lora/final_model"
    test_file = "./medical_datasets/val_dataset.json"  # Use validation set for testing
    
    print("FOCUSED INFERENCE WITH FINE-TUNED MODEL")
    print(f"Model path: {model_path}")
    
    try:
        inference = FocusedMedicalInference(model_path)
        
        if not inference.load_finetuned_model():
            return False
        
        # Load test data
        with open(test_file, 'r') as f:
            test_data = json.load(f)
        
        # Test on first 20 samples
        print("\nTesting on sample cases:")
        exact_matches = 0
        
        for i, item in enumerate(test_data[:20]):
            prediction = inference.predict(item['clinical_text'])
            target = item['target']
            
            match = prediction.lower().strip() == target.lower().strip()
            if match:
                exact_matches += 1
            
            status = "✓" if match else "✗"
            print(f"{status} Sample {i+1}:")
            print(f"  Predicted: {prediction}")
            print(f"  Target: {target}")
            print()
        
        accuracy = exact_matches / 20
        print(f"Accuracy on 20 samples: {exact_matches}/20 ({accuracy:.1%})")
        
        return True
        
    except Exception as e:
        print(f"Inference failed: {e}")
        return False

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "inference":
        success = main_inference()
    else:
        success = main_finetune()
    
    exit(0 if success else 1)