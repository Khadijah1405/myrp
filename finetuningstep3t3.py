#!/usr/bin/env python3
"""
Standard Transformers Multi-GPU Medical Fine-tuning
Uses transformers + PEFT instead of Unsloth for reliable multi-GPU training
"""

import os
import json
import pandas as pd
import torch
import numpy as np
from datetime import datetime
from typing import List, Dict
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer,
    TrainingArguments, 
    Trainer,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, TaskType
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import accelerate

# ========================================================================================
# CANDIDATE RETRIEVAL (SAME AS BEFORE)
# ========================================================================================

class MedicalCandidateRetriever:
    """BERT-based candidate retrieval"""
    
    def __init__(self, hcup_mappings_csv: str):
        print("Loading official CCS categories...")
        self.official_categories = self.load_ccs_categories(hcup_mappings_csv)
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2")
        
        print("Computing CCS category embeddings...")
        self.category_embeddings = self.encoder.encode(
            self.official_categories,
            show_progress_bar=True,
            normalize_embeddings=True
        )
        print(f"Ready with {len(self.official_categories)} CCS categories")
    
    def load_ccs_categories(self, hcup_csv_path: str) -> List[str]:
        """Load official CCS categories"""
        df = pd.read_csv(hcup_csv_path)
        categories = []
        
        for _, row in df.iterrows():
            category = row.get('category_description', '')
            if pd.notna(category) and str(category).strip():
                categories.append(str(category).strip())
        
        return list(set(categories))
    
    def get_candidates(self, clinical_text: str, top_k: int = 20) -> List[str]:
        """Get top-k candidates using BERT similarity"""
        if not clinical_text:
            return self.official_categories[:top_k]
        
        clean_text = clinical_text.replace("**", "").replace("|", " ")
        clean_text = " ".join(clean_text.split())
        
        text_embedding = self.encoder.encode([clean_text], normalize_embeddings=True)
        similarities = cosine_similarity(text_embedding, self.category_embeddings).flatten()
        
        top_indices = np.argsort(similarities)[::-1][:top_k]
        return [self.official_categories[i] for i in top_indices]

# ========================================================================================
# DATASET WITH MULTIPLE CHOICE FORMAT
# ========================================================================================

class StandardMedicalDataset(Dataset):
    """Dataset for standard transformers training"""
    
    def __init__(self, data_items: List[Dict], tokenizer, retriever, max_length: int = 2048):
        self.data_items = data_items
        self.tokenizer = tokenizer
        self.retriever = retriever
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data_items)
    
    def create_multiple_choice_prompt(self, clinical_text: str, target: str) -> str:
        """Create multiple choice prompt"""
        
        # Get candidates using BERT
        candidates = self.retriever.get_candidates(clinical_text, top_k=20)
        
        # Ensure target is in candidates
        if target not in candidates:
            candidates = candidates[:-1] + [target]
        
        # Shuffle candidates but remember correct position
        import random
        random.seed(42)
        shuffled_candidates = candidates.copy()
        random.shuffle(shuffled_candidates)
        
        correct_idx = shuffled_candidates.index(target) + 1
        
        # Create prompt in chat format
        system_msg = "You are a medical expert. Select the most appropriate diagnosis from the given options by responding with only the number."
        
        user_msg = f"""Medical case analysis. Select the most appropriate diagnosis.

CLINICAL CASE:
{clinical_text}

DIAGNOSIS OPTIONS:"""
        
        for i, category in enumerate(shuffled_candidates):
            user_msg += f"\n{i+1:2d}. {category}"
        
        user_msg += f"\n\nAnalyze the clinical findings and select the number (1-{len(shuffled_candidates)}) that best matches:"
        
        # Format for training (input + target)
        prompt = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system_msg}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{user_msg}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{correct_idx}<|eot_id|>"
        
        return prompt
    
    def __getitem__(self, idx):
        item = self.data_items[idx]
        
        # Create prompt
        text = self.create_multiple_choice_prompt(item['clinical_text'], item['target'])
        
        # Tokenize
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

# ========================================================================================
# STANDARD TRANSFORMERS FINE-TUNER
# ========================================================================================

class StandardMedicalFineTuner:
    """Multi-GPU fine-tuner using standard transformers + PEFT"""
    
    def __init__(self, config: Dict, hcup_mappings_csv: str):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.retriever = MedicalCandidateRetriever(hcup_mappings_csv)
        
        print(f"Standard Transformers Medical Fine-tuner initialized")
        print(f"Available GPUs: {torch.cuda.device_count()}")
    
    def setup_model_and_tokenizer(self):
        """Setup model and tokenizer with PEFT"""
        print("Loading base model with standard transformers...")
        
        model_name = self.config.get('base_model', "meta-llama/llama-3-8b-bnb-4bit")
        
        # Configure quantization for memory efficiency
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16
        )
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",  # Automatically distribute across GPUs
            torch_dtype=torch.float16,
            trust_remote_code=True
        )
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Configure tokenizer
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        self.tokenizer.padding_side = "right"
        
        # Configure PEFT/LoRA
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.config.get('lora_r', 32),
            lora_alpha=self.config.get('lora_alpha', 32),
            lora_dropout=self.config.get('lora_dropout', 0.1),
            target_modules=self.config.get('lora_target_modules', [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"
            ]),
            bias="none"
        )
        
        # Apply PEFT
        self.model = get_peft_model(self.model, peft_config)
        
        # Enable gradient checkpointing to save memory
        self.model.gradient_checkpointing_enable()
        
        print(f"Model loaded and configured with PEFT")
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Trainable parameters: {trainable_params:,} ({trainable_params/total_params*100:.2f}%)")
        
        return True
    
    def load_datasets(self, train_file: str, val_file: str):
        """Load training and validation datasets"""
        print(f"Loading datasets...")
        
        with open(train_file, 'r') as f:
            train_data = json.load(f)
        
        with open(val_file, 'r') as f:
            val_data = json.load(f)
        
        print(f"Loaded {len(train_data)} training samples")
        print(f"Loaded {len(val_data)} validation samples")
        
        max_length = self.config.get('max_seq_length', 2048)
        train_dataset = StandardMedicalDataset(train_data, self.tokenizer, self.retriever, max_length)
        val_dataset = StandardMedicalDataset(val_data, self.tokenizer, self.retriever, max_length)
        
        return train_dataset, val_dataset
    
    def fine_tune(self, train_dataset: Dataset, val_dataset: Dataset):
        """Fine-tune with standard transformers"""
        print("Starting standard transformers fine-tuning...")
        
        # Training arguments optimized for multi-GPU
        training_args = TrainingArguments(
            output_dir=self.config.get('output_dir', './standard_medical_lora'),
            num_train_epochs=self.config.get('num_epochs', 4),
            per_device_train_batch_size=self.config.get('batch_size', 2),
            per_device_eval_batch_size=self.config.get('eval_batch_size', 4),
            gradient_accumulation_steps=self.config.get('gradient_accumulation_steps', 2),
            learning_rate=self.config.get('learning_rate', 1e-4),
            weight_decay=self.config.get('weight_decay', 0.01),
            logging_steps=self.config.get('logging_steps', 10),
            eval_strategy="steps",
            eval_steps=self.config.get('eval_steps', 100),
            save_steps=self.config.get('save_steps', 200),
            save_total_limit=self.config.get('save_total_limit', 3),
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            warmup_steps=self.config.get('warmup_steps', 50),
            fp16=True,  # Enable mixed precision
            dataloader_pin_memory=True,
            remove_unused_columns=False,
            max_grad_norm=1.0,
            lr_scheduler_type="cosine",
            
            # Multi-GPU settings
            ddp_backend="nccl",
            ddp_find_unused_parameters=False,
            dataloader_num_workers=4,
            
            # Memory optimizations
            gradient_checkpointing=True,
            optim="adamw_torch",
            
            # Logging
            logging_first_step=True,
            report_to=[],  # Disable wandb for now
        )
        
        # Create trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=self.tokenizer,
        )
        
        # Start training
        print("Starting training...")
        trainer.train()
        
        # Save final model
        final_output_dir = os.path.join(self.config.get('output_dir', './standard_medical_lora'), 'final_model')
        trainer.save_model(final_output_dir)
        self.tokenizer.save_pretrained(final_output_dir)
        
        print(f"Training completed. Model saved to: {final_output_dir}")
        return trainer
    
    def run_full_pipeline(self, train_file: str, val_file: str):
        """Run complete pipeline"""
        print("STANDARD TRANSFORMERS MEDICAL FINE-TUNING PIPELINE")
        print("=" * 60)
        
        if not self.setup_model_and_tokenizer():
            return False
        
        train_dataset, val_dataset = self.load_datasets(train_file, val_file)
        
        trainer = self.fine_tune(train_dataset, val_dataset)
        return trainer is not None

# ========================================================================================
# INFERENCE CLASS
# ========================================================================================

class StandardMedicalInference:
    """Inference using standard transformers fine-tuned model"""
    
    def __init__(self, model_path: str, hcup_mappings_csv: str):
        self.model_path = model_path
        self.model = None
        self.tokenizer = None
        self.retriever = MedicalCandidateRetriever(hcup_mappings_csv)
    
    def load_finetuned_model(self):
        """Load fine-tuned model"""
        print(f"Loading fine-tuned model from: {self.model_path}")
        
        try:
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            
            # Load model (will automatically load PEFT weights)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.float16,
                device_map="auto"
            )
            
            self.model.eval()
            print("Fine-tuned model loaded successfully")
            return True
            
        except Exception as e:
            print(f"Failed to load model: {e}")
            return False
    
    def predict(self, clinical_text: str) -> str:
        """Generate prediction"""
        if not self.model:
            return ""
        
        # Get candidates
        candidates = self.retriever.get_candidates(clinical_text, top_k=20)
        
        # Create prompt
        system_msg = "You are a medical expert. Select the most appropriate diagnosis from the given options by responding with only the number."
        
        user_msg = f"""Medical case analysis. Select the most appropriate diagnosis.

CLINICAL CASE:
{clinical_text}

DIAGNOSIS OPTIONS:"""
        
        for i, category in enumerate(candidates):
            user_msg += f"\n{i+1:2d}. {category}"
        
        user_msg += f"\n\nAnalyze the clinical findings and select the number (1-{len(candidates)}) that best matches:"
        
        prompt = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system_msg}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{user_msg}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1800)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=5,
                    temperature=0.1,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            
            response = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:], 
                skip_special_tokens=True
            ).strip()
            
            # Parse number response
            import re
            numbers = re.findall(r'\b(\d+)\b', response)
            for num_str in numbers:
                try:
                    num = int(num_str)
                    if 1 <= num <= len(candidates):
                        return candidates[num - 1]
                except ValueError:
                    continue
            
            return ""
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return ""

# ========================================================================================
# MAIN FUNCTIONS
# ========================================================================================

def main_standard_finetune():
    """Main function for standard transformers fine-tuning"""
    
    config = {
        # Model configuration - USE LLAMA 2 (more stable than Llama 3)
        'base_model': "meta-llama/Llama-2-7b-hf",  # 7B is faster than 8B
        'max_seq_length': 2048,
        
        # PEFT configuration
        'lora_r': 32,
        'lora_alpha': 32,
        'lora_dropout': 0.1,
        'lora_target_modules': [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        
        # Training configuration
        'num_epochs': 4,
        'batch_size': 2,  # Per device
        'eval_batch_size': 4,
        'gradient_accumulation_steps': 2,
        'learning_rate': 1e-4,
        'weight_decay': 0.01,
        'warmup_steps': 50,
        
        # Paths
        'output_dir': './standard_medical_lora',
        'logging_steps': 10,
        'eval_steps': 100,
        'save_steps': 200,
        'save_total_limit': 3,
        
        # Data
        'train_file': './medical_datasets/train_dataset.json',
        'val_file': './medical_datasets/val_dataset.json',
        'hcup_mappings': 'final_hcup_mappings.csv'
    }
    
    print("STANDARD TRANSFORMERS MEDICAL FINE-TUNING")
    print("Multi-GPU with transformers + PEFT")
    print("Configuration:", json.dumps(config, indent=2))
    
    try:
        finetuner = StandardMedicalFineTuner(config, config['hcup_mappings'])
        success = finetuner.run_full_pipeline(config['train_file'], config['val_file'])
        return success
        
    except Exception as e:
        print(f"Fine-tuning failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main_standard_inference():
    """Test standard transformers fine-tuned model"""
    
    model_path = "./standard_medical_lora/final_model"
    hcup_mappings = "final_hcup_mappings.csv"
    test_file = "./medical_datasets/val_dataset.json"
    
    print("STANDARD TRANSFORMERS INFERENCE TEST")
    
    try:
        inference = StandardMedicalInference(model_path, hcup_mappings)
        
        if not inference.load_finetuned_model():
            return False
        
        # Load test data
        with open(test_file, 'r') as f:
            test_data = json.load(f)
        
        # Test on samples
        exact_matches = 0
        for i, item in enumerate(test_data[:20]):
            prediction = inference.predict(item['clinical_text'])
            target = item['target']
            
            match = prediction.lower().strip() == target.lower().strip()
            if match:
                exact_matches += 1
            
            status = "✓" if match else "✗"
            print(f"{status} Sample {i+1}: {prediction[:50]}...")
        
        accuracy = exact_matches / 20
        print(f"\nAccuracy: {exact_matches}/20 ({accuracy:.1%})")
        
        return True
        
    except Exception as e:
        print(f"Inference failed: {e}")
        return False

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "inference":
        success = main_standard_inference()
    else:
        success = main_standard_finetune()
    
    exit(0 if success else 1)