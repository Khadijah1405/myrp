#!/usr/bin/env python3
"""
Medical CCS Fine-tuning System - Optimized Based on Successful Inference Patterns
- Uses successful inference approach as training template
- Multiple choice format for better constraint
- Enhanced clinical section extraction
- Better prompt engineering based on working inference
"""
import unsloth
from unsloth import FastLanguageModel, is_bfloat16_supported

import os
import re
import json
import time
import pandas as pd
import numpy as np
from datetime import datetime
from typing import List, Dict, Set, Optional, Tuple
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import TrainingArguments, Trainer
from sklearn.model_selection import train_test_split
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import wandb

try:
    from unsloth import FastLanguageModel
    from unsloth import is_bfloat16_supported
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
# UTILITIES FROM SUCCESSFUL INFERENCE
# ========================================================================================

def normalize_ccs_label(s: str) -> str:
    """Normalization from successful inference code"""
    if not s:
        return ""
    normalized = s.strip().lower()
    normalized = re.sub(r'\s+', ' ', normalized)
    normalized = re.sub(r'[^\w\s;,()-]', '', normalized)
    return normalized

def parse_hcup_descriptions(hcup_all_descriptions) -> List[str]:
    """Parse CCS categories from various formats - from successful inference"""
    if pd.isna(hcup_all_descriptions):
        return []
    
    try:
        if isinstance(hcup_all_descriptions, str):
            if ';' in hcup_all_descriptions:
                categories = [cat.strip() for cat in hcup_all_descriptions.split(';')]
            elif ',' in hcup_all_descriptions and '[' not in hcup_all_descriptions:
                categories = [cat.strip() for cat in hcup_all_descriptions.split(',')]
            else:
                categories = [hcup_all_descriptions.strip()]
            
            # Filter valid categories
            valid_categories = []
            for cat in categories:
                normalized = normalize_ccs_label(cat)
                if normalized and len(normalized) > 3:
                    valid_categories.append(cat.strip())  # Keep original case
            
            return list(dict.fromkeys(valid_categories))  # Remove duplicates
        return []
    except Exception as e:
        print(f"Parse error: {e}")
        return []

def load_official_ccs_taxonomy(hcup_csv_path: str) -> Set[str]:
    """Load official CCS categories from successful inference approach"""
    print(f"Loading CCS taxonomy from: {hcup_csv_path}")
    
    df = pd.read_csv(hcup_csv_path)
    categories = set()
    
    for idx, row in df.iterrows():
        category = row.get('category_description', '')
        if pd.notna(category) and str(category).strip():
            categories.add(str(category).strip())  # Keep original case
    
    print(f"Loaded {len(categories)} CCS categories")
    return categories

def remove_discharge_sections(text):
    """Enhanced discharge section removal from successful inference"""
    if pd.isna(text) or text == '':
        return text
    
    text = str(text)
    
    # More comprehensive patterns from successful inference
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
        r'Hospital Course:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
        r'Brief Hospital Course:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
    ]
    
    cleaned_text = text
    for pattern in discharge_patterns:
        cleaned_text = re.sub(pattern, '', cleaned_text, flags=re.IGNORECASE | re.DOTALL)
    
    # Clean up extra whitespace
    cleaned_text = re.sub(r'\n\s*\n', '\n\n', cleaned_text)
    cleaned_text = re.sub(r'\s+', ' ', cleaned_text)
    
    return cleaned_text.strip()

def extract_clinical_sections(clinical_text: str, max_length: int = 5000) -> str:
    """Enhanced clinical section extraction with better prioritization - your specification"""
    
    # Your specified section mapping
    section_priorities = {
        'Chief Complaint': {'priority': 1, 'max_chars': 200},
        'History of Present Illness': {'priority': 2, 'max_chars': 1800},
        'Physical Exam': {'priority': 3, 'max_chars': 1000},
        'Past Medical History': {'priority': 4, 'max_chars': 1000},
        'Pertinent Results': {'priority': 5, 'max_chars': 1000},
    }

    # Find sections with improved pattern matching
    sections_found = {}
    for section_name, config in section_priorities.items():
        patterns = [
            f"{section_name}:",
            f"**{section_name}**:",
            f"{section_name.upper()}:",
            f"_{section_name}_:",
            # Handle abbreviated forms
            f"CC:" if section_name == "Chief Complaint" else None,
            f"HPI:" if section_name == "History of Present Illness" else None,
            f"PMH:" if section_name == "Past Medical History" else None,
            f"PE:" if section_name == "Physical Exam" else None,
        ]
        patterns = [p for p in patterns if p is not None]
        
        for pattern in patterns:
            # More flexible regex pattern
            match = re.search(
                f"{re.escape(pattern)}\\s*(.*?)(?=(?:{'|'.join(re.escape(s+':') for s in section_priorities.keys())})|$)", 
                clinical_text, 
                re.IGNORECASE | re.DOTALL
            )
            if match:
                content = match.group(1).strip()
                if content and len(content) > 10:
                    sections_found[section_name] = content[:config['max_chars']]
                break
    
    # Build output prioritizing most important sections
    clinical_parts = []
    current_length = 0
    
    # Sort by priority
    sorted_sections = sorted(
        [(name, content) for name, content in sections_found.items()],
        key=lambda x: section_priorities[x[0]]['priority']
    )
    
    for section_name, content in sorted_sections:
        if current_length >= max_length:
            break
            
        section_text = f"{section_name}: {content}"
        
        if current_length + len(section_text) <= max_length:
            clinical_parts.append(section_text)
            current_length += len(section_text) + 3  # +3 for separator
        else:
            # Truncate to fit
            remaining = max_length - current_length
            if remaining > 50:  # Only add if meaningful space left
                truncated = section_text[:remaining-3] + "..."
                clinical_parts.append(truncated)
            break
    
    if clinical_parts:
        return " | ".join(clinical_parts)
    else:
        # Fallback - just clean and truncate
        clean = re.sub(r'\*\*([^*]+)\*\*', r'\1', clinical_text)
        return clean[:max_length]

# ========================================================================================
# CANDIDATE GENERATION (FROM SUCCESSFUL INFERENCE)
# ========================================================================================

class CCSCandidateGenerator:
    """Generate candidates like the successful inference system"""
    
    def __init__(self, official_categories: Set[str]):
        self.official_categories = list(official_categories)
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2")
        
        print("Computing category embeddings for training...")
        self.category_embeddings = self.encoder.encode(
            self.official_categories,
            show_progress_bar=True,
            normalize_embeddings=True
        )
        print("Embeddings ready for training")
    
    def get_candidates(self, clinical_text: str, top_k: int = 20) -> List[str]:
        """Get top candidates using BERT similarity - from successful inference"""
        if not clinical_text:
            return self.official_categories[:top_k]
        
        # Clean text
        clean_text = re.sub(r'\*\*([^*]+)\*\*', r'\1', clinical_text)
        clean_text = re.sub(r'\s+', ' ', clean_text.strip())
        
        # Get similarities
        text_embedding = self.encoder.encode([clean_text], normalize_embeddings=True)
        similarities = cosine_similarity(text_embedding, self.category_embeddings).flatten()
        
        # Return top candidates
        top_indices = np.argsort(similarities)[::-1][:top_k]
        return [self.official_categories[i] for i in top_indices]

# ========================================================================================
# MULTIPLE CHOICE DATASET (BASED ON SUCCESSFUL INFERENCE FORMAT)
# ========================================================================================

class MultipleChoiceCCSDataset(Dataset):
    """Dataset using multiple choice format like successful inference"""
    
    def __init__(self, data_items: List[Dict], tokenizer, candidate_generator, max_length: int = 2048):
        self.data_items = data_items
        self.tokenizer = tokenizer
        self.candidate_generator = candidate_generator
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data_items)
    
    def create_multiple_choice_prompt(self, clinical_text: str, target: str, candidates: List[str]) -> str:
        """Create multiple choice prompt matching successful inference format"""
        
        # Ensure target is in candidates, place it randomly
        if target not in candidates:
            # Replace last candidate with target
            candidates = candidates[:-1] + [target]
        
        # Shuffle candidates but remember correct position
        import random
        random.seed(42)  # For reproducibility
        shuffled_candidates = candidates.copy()
        random.shuffle(shuffled_candidates)
        
        correct_idx = shuffled_candidates.index(target) + 1
        
        # Build prompt similar to successful inference
        prompt = f"""Medical case analysis. Select the most appropriate diagnosis.

CLINICAL CASE:
{clinical_text}

DIAGNOSIS OPTIONS:"""
        
        for i, category in enumerate(shuffled_candidates):
            prompt += f"\n{i+1:2d}. {category}"
        
        prompt += f"\n\nAnalyze the clinical findings and select the number (1-{len(shuffled_candidates)}) that best matches:\nAnswer: {correct_idx}"
        
        return prompt
    
    def __getitem__(self, idx):
        item = self.data_items[idx]
        
        clinical_text = item['clinical_text']
        target = item['target']
        
        # Get candidates using the same method as successful inference
        candidates = self.candidate_generator.get_candidates(clinical_text, top_k=20)
        
        # Create multiple choice prompt
        prompt = self.create_multiple_choice_prompt(clinical_text, target, candidates)
        
        # Tokenize
        try:
            encoding = self.tokenizer(
                prompt,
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
# FINE-TUNING CLASS BASED ON SUCCESSFUL INFERENCE PATTERNS
# ========================================================================================

class OptimizedMedicalCCSFineTuner:
    """Fine-tuning system optimized based on successful inference patterns"""
    
    def __init__(self, config: Dict, hcup_mappings_csv: str):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load official categories like successful inference
        self.official_categories = load_official_ccs_taxonomy(hcup_mappings_csv)
        self.candidate_generator = CCSCandidateGenerator(self.official_categories)
        
        print(f"Optimized Medical CCS Fine-tuner initialized")
        print(f"Device: {self.device}")
        print(f"Official categories: {len(self.official_categories)}")
        
        # Initialize wandb if configured
        if config.get('use_wandb', False):
            wandb.init(
                project=config.get('wandb_project', 'optimized-medical-ccs'),
                name=config.get('run_name', f"opt-ccs-{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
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
                r=self.config.get('lora_r', 32),
                target_modules=self.config.get('lora_target_modules', [
                    "q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"
                ]),
                lora_alpha=self.config.get('lora_alpha', 32),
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
            
            print(f"Model loaded successfully with LoRA")
            print(f"Trainable parameters: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")
            return True
            
        except Exception as e:
            print(f"Model loading failed: {e}")
            return False
    
    def prepare_training_data(self, csv_path: str) -> Tuple[List[Dict], List[Dict]]:
        """Prepare training data using successful inference approach"""
        print(f"Preparing training data from: {csv_path}")
        
        df = pd.read_csv(csv_path)
        print(f"Loaded {len(df)} records from CSV")
        
        # Text columns from successful inference
        text_columns = [
            'Chief Complaint', 'History of Present Illness', 
            'Past Medical History', 'Physical Exam', 
            'Pertinent Results', 'Brief Hospital Course'
        ]
        
        training_items = []
        skipped_reasons = {'no_target': 0, 'no_text': 0, 'too_short': 0}
        
        for idx, row in df.iterrows():
            # Use hcup_all_descriptions like successful inference
            valid_targets = parse_hcup_descriptions(row.get('hcup_all_descriptions'))
            if not valid_targets:
                skipped_reasons['no_target'] += 1
                continue
            
            # Use first target as primary (like successful inference)
            target = valid_targets[0]
            
            # Build clinical text
            clinical_components = []
            for field in text_columns:
                if field in df.columns and pd.notna(row.get(field)):
                    content = str(row[field]).strip()
                    if content and content.lower() not in ['nan', 'none', '', 'not available', 'n/a']:
                        clinical_components.append(f"**{field}**: {content}")
            
            if not clinical_components:
                skipped_reasons['no_text'] += 1
                continue
            
            # Combine and process text like successful inference
            clinical_text = "\n\n".join(clinical_components)
            clinical_text = remove_discharge_sections(clinical_text)
            processed_text = extract_clinical_sections(clinical_text, max_length=5000)
            
            if len(processed_text) < 200:
                skipped_reasons['too_short'] += 1
                continue
            
            training_item = {
                "subject_id": int(row['subject_id']) if pd.notna(row['subject_id']) else None,
                "hadm_id": int(row['hadm_id']) if pd.notna(row['hadm_id']) else None,
                "clinical_text": processed_text,
                "target": target,
                "valid_targets": valid_targets
            }
            
            training_items.append(training_item)
        
        print(f"Skipped records: {skipped_reasons}")
        print(f"Valid training items: {len(training_items)}")
        
        if len(training_items) == 0:
            return [], []
        
        # Train/validation split
        train_items, val_items = train_test_split(
            training_items, 
            test_size=self.config.get('val_split', 0.15),
            random_state=42
        )
        
        print(f"Final split: {len(train_items)} training, {len(val_items)} validation samples")
        return train_items, val_items
    
    def create_datasets(self, train_items: List[Dict], val_items: List[Dict]):
        """Create datasets using multiple choice format"""
        max_length = self.config.get('max_seq_length', 2048)
        
        train_dataset = MultipleChoiceCCSDataset(
            train_items, self.tokenizer, self.candidate_generator, max_length
        )
        val_dataset = MultipleChoiceCCSDataset(
            val_items, self.tokenizer, self.candidate_generator, max_length
        )
        
        return train_dataset, val_dataset
    
    def fine_tune(self, train_dataset: Dataset, val_dataset: Dataset):
        """Fine-tune with optimized configuration"""
        print("Starting optimized fine-tuning...")
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=self.config.get('output_dir', './optimized_medical_ccs_lora'),
            num_train_epochs=self.config.get('num_epochs', 3),
            per_device_train_batch_size=self.config.get('batch_size', 1),
            per_device_eval_batch_size=self.config.get('eval_batch_size', 2),
            gradient_accumulation_steps=self.config.get('gradient_accumulation_steps', 8),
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
        final_output_dir = os.path.join(self.config.get('output_dir', './optimized_medical_ccs_lora'), 'final_model')
        trainer.save_model(final_output_dir)
        self.tokenizer.save_pretrained(final_output_dir)
        
        print(f"Optimized fine-tuning completed. Model saved to: {final_output_dir}")
        return trainer
    
    def run_full_pipeline(self, csv_path: str):
        """Run complete optimized fine-tuning pipeline"""
        print("OPTIMIZED MEDICAL CCS FINE-TUNING PIPELINE")
        print("=" * 60)
        
        # Load base model
        if not self.load_base_model():
            print("Failed to load base model")
            return False
        
        # Prepare data
        train_items, val_items = self.prepare_training_data(csv_path)
        if not train_items:
            print("No training data available")
            return False
        
        # Create datasets
        train_dataset, val_dataset = self.create_datasets(train_items, val_items)
        
        # Fine-tune
        trainer = self.fine_tune(train_dataset, val_dataset)
        
        if trainer is None:
            print("Fine-tuning failed!")
            return False
        
        print("Optimized fine-tuning pipeline completed successfully!")
        return True

# ========================================================================================
# INFERENCE USING FINE-TUNED MODEL (MULTIPLE CHOICE FORMAT)
# ========================================================================================

class OptimizedFineTunedInference:
    """Inference using fine-tuned model with multiple choice format"""
    
    def __init__(self, model_path: str, hcup_mappings_csv: str):
        self.model_path = model_path
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load components like successful inference
        self.official_categories = load_official_ccs_taxonomy(hcup_mappings_csv)
        self.candidate_generator = CCSCandidateGenerator(self.official_categories)
    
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
        """Generate prediction using multiple choice format"""
        if not self.model:
            return ""
        
        # Get candidates like successful inference
        candidates = self.candidate_generator.get_candidates(clinical_text, top_k=20)
        
        # Create multiple choice prompt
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
                    max_new_tokens=5,  # Just need a number
                    temperature=0.1,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            
            response = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:], 
                skip_special_tokens=True
            ).strip()
            
            # Parse number response
            choice_num = self.parse_response(response, len(candidates))
            
            if 1 <= choice_num <= len(candidates):
                return candidates[choice_num - 1]
            
            return ""
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return ""
    
    def parse_response(self, response: str, max_choice: int) -> int:
        """Parse response to extract choice number"""
        if not response:
            return 0
        
        # Look for numbers in response
        numbers = re.findall(r'\b(\d+)\b', response)
        for num_str in numbers:
            try:
                num = int(num_str)
                if 1 <= num <= max_choice:
                    return num
            except ValueError:
                continue
        
        return 0

# ========================================================================================
# EVALUATION FUNCTION
# ========================================================================================

def evaluate_optimized_model(inference_model, test_csv: str, num_samples: int = 100):
    """Evaluate the optimized model"""
    print(f"Evaluating optimized model on {num_samples} samples...")
    
    df = pd.read_csv(test_csv)
    
    results = []
    exact_matches = 0
    partial_matches = 0
    
    text_columns = [
        'Chief Complaint', 'History of Present Illness', 
        'Past Medical History', 'Physical Exam', 
        'Pertinent Results', 'Brief Hospital Course'
    ]
    
    for i in range(min(num_samples, len(df))):
        row = df.iloc[i]
        
        # Get targets
        valid_targets = parse_hcup_descriptions(row.get('hcup_all_descriptions'))
        if not valid_targets:
            continue
        
        # Build clinical text same way as training
        clinical_components = []
        for field in text_columns:
            if field in df.columns and pd.notna(row.get(field)):
                content = str(row[field]).strip()
                if content and content.lower() not in ['nan', 'none', '']:
                    clinical_components.append(f"**{field}**: {content}")
        
        if not clinical_components:
            continue
        
        clinical_text = "\n\n".join(clinical_components)
        clinical_text = remove_discharge_sections(clinical_text)
        processed_text = extract_clinical_sections(clinical_text, max_length=5000)
        
        if len(processed_text) < 100:
            continue
        
        prediction = inference_model.predict(processed_text)
        
        # Evaluate against all valid targets
        exact_match = any(normalize_ccs_label(prediction) == normalize_ccs_label(target) 
                         for target in valid_targets)
        partial_match = any(normalize_ccs_label(prediction) in normalize_ccs_label(target) or
                           normalize_ccs_label(target) in normalize_ccs_label(prediction)
                           for target in valid_targets) if prediction else False
        
        if exact_match:
            exact_matches += 1
        elif partial_match:
            partial_matches += 1
        
        result = {
            'sample_id': i,
            'clinical_text_preview': processed_text[:200] + "..." if len(processed_text) > 200 else processed_text,
            'prediction': prediction,
            'valid_targets': valid_targets,
            'exact_match': exact_match,
            'partial_match': partial_match,
        }
        results.append(result)
        
        if (i + 1) % 10 == 0:
            status = "✓" if exact_match else "~" if partial_match else "✗"
            print(f"Sample {i+1}: {status} {prediction}")
    
    # Calculate metrics
    total_evaluated = len(results)
    exact_accuracy = exact_matches / total_evaluated if total_evaluated > 0 else 0
    partial_accuracy = (exact_matches + partial_matches) / total_evaluated if total_evaluated > 0 else 0
    
    print(f"\nEvaluation Results:")
    print(f"Total samples evaluated: {total_evaluated}")
    print(f"Exact matches: {exact_matches} ({exact_accuracy:.1%})")
    print(f"Partial matches: {partial_matches} ({partial_matches/total_evaluated:.1%})")
    print(f"Combined accuracy: {partial_accuracy:.1%}")
    
    return results, {
        'exact_accuracy': exact_accuracy,
        'partial_accuracy': partial_accuracy,
        'total_samples': total_evaluated
    }

# ========================================================================================
# MAIN FUNCTIONS
# ========================================================================================

def main_optimized_finetune():
    """Main function for optimized fine-tuning"""
    
    config = {
        # Model configuration
        'base_model': "unsloth/llama-3-8b-bnb-4bit",
        'max_seq_length': 2048,
        
        # LoRA configuration
        'lora_r': 32,
        'lora_alpha': 32,
        'lora_dropout': 0.1,
        'lora_target_modules': ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        
        # Training configuration
        'num_epochs': 3,
        'batch_size': 1,
        'eval_batch_size': 2,
        'gradient_accumulation_steps': 8,
        'learning_rate': 1e-4,
        'weight_decay': 0.01,
        'warmup_steps': 100,
        
        # Data configuration
        'val_split': 0.15,
        
        # Logging and saving
        'output_dir': './optimized_medical_ccs_lora',
        'logging_steps': 10,
        'eval_steps': 100,
        'save_steps': 200,
        'save_total_limit': 3,
        
        # Wandb (optional)
        'use_wandb': False,
        'wandb_project': 'optimized-medical-ccs',
        'run_name': f"opt-ccs-{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        
        # Input data
        'input_csv': os.environ.get("INPUT_CSV", "textfinal_hcup_categories_FIXEDsmall.csv"),
        'hcup_mappings': os.environ.get("HCUP_MAPPINGS", "final_hcup_mappings.csv")
    }
    
    print("OPTIMIZED MEDICAL CCS FINE-TUNING")
    print("Configuration:", json.dumps(config, indent=2))
    
    try:
        finetuner = OptimizedMedicalCCSFineTuner(config, config['hcup_mappings'])
        success = finetuner.run_full_pipeline(config['input_csv'])
        return success
        
    except Exception as e:
        print(f"Optimized fine-tuning failed: {e}")
        return False

def main_optimized_inference():
    """Main function for optimized inference with fine-tuned model"""
    
    model_path = os.environ.get("FINETUNED_MODEL", "./optimized_medical_ccs_lora/final_model")
    test_csv = os.environ.get("TEST_CSV", "textfinal_hcup_categories_FIXEDsmall.csv")
    hcup_mappings = os.environ.get("HCUP_MAPPINGS", "final_hcup_mappings.csv")
    
    print("OPTIMIZED INFERENCE WITH FINE-TUNED MODEL")
    print(f"Model path: {model_path}")
    print(f"HCUP mappings: {hcup_mappings}")
    
    try:
        inference = OptimizedFineTunedInference(model_path, hcup_mappings)
        
        if not inference.load_finetuned_model():
            return False
        
        # Run comprehensive evaluation
        results, metrics = evaluate_optimized_model(inference, test_csv, num_samples=100)
        
        # Show detailed results
        print(f"\nDetailed Results:")
        for i, result in enumerate(results[:20]):  # Show first 20
            status = "✓" if result['exact_match'] else "~" if result['partial_match'] else "✗"
            print(f"{status} Sample {i+1}:")
            print(f"  Clinical: {result['clinical_text_preview']}")
            print(f"  Predicted: {result['prediction']}")
            print(f"  Targets: {', '.join(result['valid_targets'][:3])}...")  # Show first 3 targets
            print()
        
        # Save results
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        results_file = f"optimized_evaluation_results_{timestamp}.json"
        
        with open(results_file, 'w') as f:
            json.dump({
                'results': results,
                'metrics': metrics,
                'config': {
                    'model_path': model_path,
                    'test_csv': test_csv,
                    'hcup_mappings': hcup_mappings,
                    'evaluation_date': timestamp
                }
            }, f, indent=2)
        
        print(f"Results saved to: {results_file}")
        return True
        
    except Exception as e:
        print(f"Optimized inference failed: {e}")
        return False

# ========================================================================================
# COMPARISON BETWEEN ORIGINAL AND FINE-TUNED
# ========================================================================================

def compare_original_vs_finetuned():
    """Compare original inference vs fine-tuned model"""
    
    test_csv = os.environ.get("TEST_CSV", "textfinal_hcup_categories_FIXEDsmall.csv")
    hcup_mappings = os.environ.get("HCUP_MAPPINGS", "final_hcup_mappings.csv")
    finetuned_model_path = os.environ.get("FINETUNED_MODEL", "./optimized_medical_ccs_lora/final_model")
    
    print("COMPARING ORIGINAL INFERENCE VS FINE-TUNED MODEL")
    print("=" * 60)
    
    # Load both systems
    print("Loading original inference system...")
    from document_2_code import SimpleLLMInference  # Assuming the original code is in this file
    original_system = SimpleLLMInference(hcup_mappings)
    if not original_system.load_model():
        print("Failed to load original system")
        return False
    
    print("Loading fine-tuned system...")
    finetuned_system = OptimizedFineTunedInference(finetuned_model_path, hcup_mappings)
    if not finetuned_system.load_finetuned_model():
        print("Failed to load fine-tuned system")
        return False
    
    # Test on sample data
    df = pd.read_csv(test_csv)
    num_samples = min(50, len(df))
    
    comparison_results = []
    
    text_columns = [
        'Chief Complaint', 'History of Present Illness', 
        'Past Medical History', 'Physical Exam', 
        'Pertinent Results', 'Brief Hospital Course'
    ]
    
    for i in range(num_samples):
        row = df.iloc[i]
        
        # Get targets
        valid_targets = parse_hcup_descriptions(row.get('hcup_all_descriptions'))
        if not valid_targets:
            continue
        
        # Build clinical text
        clinical_components = []
        for field in text_columns:
            if field in df.columns and pd.notna(row.get(field)):
                content = str(row[field]).strip()
                if content and content.lower() not in ['nan', 'none', '']:
                    clinical_components.append(f"**{field}**: {content}")
        
        if not clinical_components:
            continue
        
        clinical_text = "\n\n".join(clinical_components)
        clinical_text = remove_discharge_sections(clinical_text)
        processed_text = extract_clinical_sections(clinical_text, max_length=5000)
        
        if len(processed_text) < 100:
            continue
        
        # Get predictions from both systems
        try:
            # Original system prediction
            qa_item = {
                "messages": [{"role": "user", "content": clinical_text}],
                "valid_targets": valid_targets
            }
            original_pred, original_success = original_system.predict_one(qa_item)
            
            # Fine-tuned system prediction
            finetuned_pred = finetuned_system.predict(processed_text)
            
            # Evaluate both
            def eval_pred(pred, targets):
                return any(normalize_ccs_label(pred) == normalize_ccs_label(target) 
                          for target in targets)
            
            original_exact = eval_pred(original_pred, valid_targets)
            finetuned_exact = eval_pred(finetuned_pred, valid_targets)
            
            comparison_results.append({
                'sample_id': i,
                'clinical_preview': processed_text[:150] + "...",
                'targets': valid_targets,
                'original_pred': original_pred,
                'finetuned_pred': finetuned_pred,
                'original_exact': original_exact,
                'finetuned_exact': finetuned_exact,
                'both_correct': original_exact and finetuned_exact,
                'only_original': original_exact and not finetuned_exact,
                'only_finetuned': not original_exact and finetuned_exact,
                'both_wrong': not original_exact and not finetuned_exact
            })
            
            if (i + 1) % 10 == 0:
                print(f"Processed {i + 1}/{num_samples} comparisons...")
        
        except Exception as e:
            print(f"Error on sample {i}: {e}")
            continue
    
    # Calculate comparison metrics
    if comparison_results:
        total = len(comparison_results)
        original_accuracy = sum(r['original_exact'] for r in comparison_results) / total
        finetuned_accuracy = sum(r['finetuned_exact'] for r in comparison_results) / total
        
        both_correct = sum(r['both_correct'] for r in comparison_results)
        only_original = sum(r['only_original'] for r in comparison_results)
        only_finetuned = sum(r['only_finetuned'] for r in comparison_results)
        both_wrong = sum(r['both_wrong'] for r in comparison_results)
        
        print(f"\nCOMPARISON RESULTS:")
        print(f"Total samples: {total}")
        print(f"Original accuracy: {original_accuracy:.1%}")
        print(f"Fine-tuned accuracy: {finetuned_accuracy:.1%}")
        print(f"Both correct: {both_correct} ({both_correct/total:.1%})")
        print(f"Only original correct: {only_original} ({only_original/total:.1%})")
        print(f"Only fine-tuned correct: {only_finetuned} ({only_finetuned/total:.1%})")
        print(f"Both wrong: {both_wrong} ({both_wrong/total:.1%})")
        
        # Show examples where they differ
        print(f"\nExamples where predictions differ:")
        differ_cases = [r for r in comparison_results if r['original_pred'] != r['finetuned_pred']]
        for case in differ_cases[:10]:
            print(f"Sample {case['sample_id']}:")
            print(f"  Clinical: {case['clinical_preview']}")
            print(f"  Targets: {', '.join(case['targets'][:2])}")
            print(f"  Original: {case['original_pred']} {'✓' if case['original_exact'] else '✗'}")
            print(f"  Fine-tuned: {case['finetuned_pred']} {'✓' if case['finetuned_exact'] else '✗'}")
            print()
        
        # Save comparison
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        comparison_file = f"comparison_results_{timestamp}.json"
        
        with open(comparison_file, 'w') as f:
            json.dump({
                'comparison_results': comparison_results,
                'summary': {
                    'total_samples': total,
                    'original_accuracy': original_accuracy,
                    'finetuned_accuracy': finetuned_accuracy,
                    'both_correct': both_correct,
                    'only_original': only_original,
                    'only_finetuned': only_finetuned,
                    'both_wrong': both_wrong
                }
            }, f, indent=2)
        
        print(f"Comparison saved to: {comparison_file}")
        return True
    
    return False

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "inference":
            success = main_optimized_inference()
        elif sys.argv[1] == "compare":
            success = compare_original_vs_finetuned()
        else:
            success = main_optimized_finetune()
    else:
        success = main_optimized_finetune()
    
    exit(0 if success else 1)