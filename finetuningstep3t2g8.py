#!/usr/bin/env python3
"""
Hybrid Medical Diagnosis System: Fine-tuning + Retrieval
Combines your successful BERT retrieval with enhanced LoRA fine-tuning
Maintains the two-step approach that worked: BERT → LLM
"""

import os
import json
import pandas as pd
import torch
import numpy as np
from datetime import datetime
from typing import List, Dict
from torch.utils.data import Dataset
from transformers import TrainingArguments, Trainer
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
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
# CANDIDATE RETRIEVAL (FROM YOUR SUCCESSFUL SYSTEM)
# ========================================================================================

class MedicalCandidateRetriever:
    """BERT-based candidate retrieval - keeping your successful approach"""
    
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
        
        return list(set(categories))  # Remove duplicates
    
    def get_candidates(self, clinical_text: str, top_k: int = 20) -> List[str]:
        """Get top-k candidates using BERT similarity - your successful method"""
        if not clinical_text:
            return self.official_categories[:top_k]
        
        # Clean text
        clean_text = clinical_text.replace("**", "").replace("|", " ")
        clean_text = " ".join(clean_text.split())
        
        # Get similarities
        text_embedding = self.encoder.encode([clean_text], normalize_embeddings=True)
        similarities = cosine_similarity(text_embedding, self.category_embeddings).flatten()
        
        # Return top candidates
        top_indices = np.argsort(similarities)[::-1][:top_k]
        return [self.official_categories[i] for i in top_indices]

# ========================================================================================
# ENHANCED DATASET WITH CANDIDATES
# ========================================================================================

class HybridMedicalDataset(Dataset):
    """Dataset that includes candidate selection like your successful system"""
    
    def __init__(self, data_items: List[Dict], tokenizer, retriever, max_length: int = 2048):
        self.data_items = data_items
        self.tokenizer = tokenizer
        self.retriever = retriever
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data_items)
    
    def create_multiple_choice_prompt(self, clinical_text: str, target: str) -> str:
        """Create multiple choice prompt using BERT candidates"""
        
        # Get candidates using BERT (like your successful system)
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
        
        # Create prompt matching your successful format
        prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a medical expert. Select the most appropriate diagnosis from the given options.<|eot_id|><|start_header_id|>user<|end_header_id|>

Medical case analysis. Select the most appropriate diagnosis.

CLINICAL CASE:
{clinical_text}

DIAGNOSIS OPTIONS:"""
        
        for i, category in enumerate(shuffled_candidates):
            prompt += f"\n{i+1:2d}. {category}"
        
        prompt += f"\n\nAnalyze the clinical findings and select the number (1-{len(shuffled_candidates)}) that best matches:\nAnswer: {correct_idx}<|eot_id|>"""
        
        return prompt
    
    def __getitem__(self, idx):
        item = self.data_items[idx]
        
        # Create hybrid prompt with candidates
        text = self.create_multiple_choice_prompt(item['clinical_text'], item['target'])
        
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
            print(f"Tokenization error: {e}")
            # Fallback encoding
            fallback = self.tokenizer(
                "Error",
                truncation=True,
                max_length=self.max_length,
                padding="max_length",
                return_tensors="pt"
            )
            return {
                'input_ids': fallback['input_ids'].squeeze(),
                'attention_mask': fallback['attention_mask'].squeeze(),
                'labels': fallback['input_ids'].squeeze()
            }

# ========================================================================================
# ENHANCED FINE-TUNER
# ========================================================================================

class HybridMedicalFineTuner:
    """Enhanced fine-tuner with higher LoRA capacity"""
    
    def __init__(self, config: Dict, hcup_mappings_csv: str):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Initialize retriever
        self.retriever = MedicalCandidateRetriever(hcup_mappings_csv)
        
        print(f"Hybrid Medical Fine-tuner initialized")
        print(f"Device: {self.device}")
    
    def load_base_model(self):
        """Load base model with enhanced LoRA configuration"""
        if not UNSLOTH_OK:
            print("Error: Unsloth required")
            return False
        
        print("Loading base model with enhanced LoRA...")
        try:
            model_name = self.config.get('base_model', "unsloth/llama-3-8b-bnb-4bit")
            
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_name,
                max_seq_length=self.config.get('max_seq_length', 2048),
                dtype=None,
                load_in_4bit=True,
                device_map={"": 0},  # Force everything to GPU 0
            )
            
            # Enhanced LoRA configuration
            self.model = FastLanguageModel.get_peft_model(
                self.model,
                r=self.config.get('lora_r', 64),  # Increased capacity
                target_modules=self.config.get('lora_target_modules', [
                    "q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj",
                    "embed_tokens", "lm_head"  # Added more modules
                ]),
                lora_alpha=self.config.get('lora_alpha', 64),
                lora_dropout=self.config.get('lora_dropout', 0.1),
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
            
            print(f"Model loaded with enhanced LoRA")
            print(f"Trainable parameters: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")
            return True
            
        except Exception as e:
            print(f"Model loading failed: {e}")
            return False
    
    def load_datasets(self, train_file: str, val_file: str):
        """Load datasets with hybrid approach"""
        print(f"Loading hybrid datasets...")
        
        try:
            with open(train_file, 'r') as f:
                train_data = json.load(f)
            
            with open(val_file, 'r') as f:
                val_data = json.load(f)
            
            print(f"Loaded {len(train_data)} training samples")
            print(f"Loaded {len(val_data)} validation samples")
            
            # Create hybrid datasets
            max_length = self.config.get('max_seq_length', 2048)
            train_dataset = HybridMedicalDataset(train_data, self.tokenizer, self.retriever, max_length)
            val_dataset = HybridMedicalDataset(val_data, self.tokenizer, self.retriever, max_length)
            
            return train_dataset, val_dataset
            
        except Exception as e:
            print(f"Dataset loading failed: {e}")
            return None, None
    
    def fine_tune(self, train_dataset: Dataset, val_dataset: Dataset):
        """Fine-tune with conservative settings"""
        print("Starting hybrid fine-tuning...")
        
        # Enhanced training arguments for multi-GPU
        training_args = TrainingArguments(
            output_dir=self.config.get('output_dir', './hybrid_medical_lora'),
            num_train_epochs=self.config.get('num_epochs', 4),
            per_device_train_batch_size=self.config.get('batch_size', 2),  # Increased for multi-GPU
            per_device_eval_batch_size=self.config.get('eval_batch_size', 4),
            gradient_accumulation_steps=self.config.get('gradient_accumulation_steps', 2),  # Reduced since using more GPUs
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
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            dataloader_pin_memory=False,
            remove_unused_columns=False,
            max_grad_norm=1.0,
            lr_scheduler_type="cosine",
            # Multi-GPU settings
            dataloader_num_workers=4,  # Parallel data loading
            ddp_find_unused_parameters=False,  # Optimization for DDP
            ddp_backend="nccl",  # Best backend for multi-GPU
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
        
        try:
            trainer.train()
        except Exception as e:
            print(f"Training failed: {e}")
            return None
        
        # Save final model
        final_output_dir = os.path.join(self.config.get('output_dir', './hybrid_medical_lora'), 'final_model')
        trainer.save_model(final_output_dir)
        self.tokenizer.save_pretrained(final_output_dir)
        
        print(f"Hybrid fine-tuning completed. Model saved to: {final_output_dir}")
        return trainer
    
    def run_full_pipeline(self, train_file: str, val_file: str):
        """Run complete hybrid pipeline"""
        print("HYBRID MEDICAL DIAGNOSIS FINE-TUNING PIPELINE")
        print("=" * 60)
        
        if not self.load_base_model():
            return False
        
        train_dataset, val_dataset = self.load_datasets(train_file, val_file)
        if train_dataset is None:
            return False
        
        trainer = self.fine_tune(train_dataset, val_dataset)
        return trainer is not None

# ========================================================================================
# HYBRID INFERENCE (MAINTAINS YOUR SUCCESSFUL APPROACH)
# ========================================================================================

class HybridMedicalInference:
    """Inference that maintains your successful BERT → LLM approach"""
    
    def __init__(self, model_path: str, hcup_mappings_csv: str):
        self.model_path = model_path
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Initialize retriever (your successful component)
        self.retriever = MedicalCandidateRetriever(hcup_mappings_csv)
    
    def load_finetuned_model(self):
        """Load the fine-tuned model"""
        if not UNSLOTH_OK:
            return False
        
        print(f"Loading hybrid model from: {self.model_path}")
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
            
            print("Hybrid model loaded successfully")
            return True
            
        except Exception as e:
            print(f"Failed to load model: {e}")
            return False
    
    def predict(self, clinical_text: str) -> str:
        """Predict using hybrid approach - BERT → LLM like your successful system"""
        if not self.model:
            return ""
        
        # Step 1: BERT retrieval (your successful approach)
        candidates = self.retriever.get_candidates(clinical_text, top_k=20)
        
        # Step 2: LLM reasoning with candidates
        prompt = f"""Medical case analysis. Select the most appropriate diagnosis.

CLINICAL CASE:
{clinical_text}

DIAGNOSIS OPTIONS:"""
        
        for i, category in enumerate(candidates):
            prompt += f"\n{i+1:2d}. {category}"
        
        prompt += f"\n\nAnalyze the clinical findings and select the number (1-{len(candidates)}) that best matches:\nAnswer:"
        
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

def main_hybrid_finetune():
    """Main function for hybrid fine-tuning"""
    
    # Force single GPU to avoid distributed training issues
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    
    config = {
        # Model configuration
        'base_model': "unsloth/llama-3-8b-bnb-4bit",
        'max_seq_length': 2048,
        
        # Enhanced LoRA configuration
        'lora_r': 64,  # Increased capacity
        'lora_alpha': 64,
        'lora_dropout': 0.1,
        'lora_target_modules': [
            "q_proj", "k_proj", "v_proj", "o_proj", 
            "gate_proj", "up_proj", "down_proj",
            "embed_tokens", "lm_head"  # Added more modules
        ],
        
        # Single GPU optimized training (avoiding multi-GPU device issues)
        'num_epochs': 4,
        'batch_size': 4,  # Increase batch size since using single powerful GPU
        'eval_batch_size': 8,
        'gradient_accumulation_steps': 4,  # Maintain effective batch size
        'learning_rate': 1e-4,
        'weight_decay': 0.01,
        'warmup_steps': 50,
        
        # Paths
        'output_dir': './hybrid_medical_lora',
        'logging_steps': 10,
        'eval_steps': 100,
        'save_steps': 200,
        'save_total_limit': 3,
        
        # Data
        'train_file': './medical_datasets/train_dataset.json',
        'val_file': './medical_datasets/val_dataset.json',
        'hcup_mappings': 'final_hcup_mappings.csv'
    }
    
    print("HYBRID MEDICAL DIAGNOSIS FINE-TUNING")
    print("Combines your successful BERT retrieval + enhanced LoRA")
    
    try:
        finetuner = HybridMedicalFineTuner(config, config['hcup_mappings'])
        success = finetuner.run_full_pipeline(config['train_file'], config['val_file'])
        return success
        
    except Exception as e:
        print(f"Hybrid fine-tuning failed: {e}")
        return False

def main_hybrid_inference():
    """Test hybrid system"""
    
    model_path = "./hybrid_medical_lora/final_model"
    hcup_mappings = "final_hcup_mappings.csv"
    test_file = "./medical_datasets/val_dataset.json"
    
    print("HYBRID INFERENCE TEST")
    print("Maintains your successful BERT → LLM approach")
    
    try:
        inference = HybridMedicalInference(model_path, hcup_mappings)
        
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
            print(f"{status} Sample {i+1}: {prediction}")
        
        accuracy = exact_matches / 20
        print(f"\nAccuracy: {exact_matches}/20 ({accuracy:.1%})")
        print("Should be better than your baseline 82/500 (16.4%)")
        
        return True
        
    except Exception as e:
        print(f"Inference failed: {e}")
        return False

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "inference":
        success = main_hybrid_inference()
    else:
        success = main_hybrid_finetune()
    
    exit(0 if success else 1)