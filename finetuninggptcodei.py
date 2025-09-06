#!/usr/bin/env python3
"""
Improved Hybrid Medical Diagnosis: Retriever + Unsloth LoRA
Key improvements:
- Better memory management and GPU utilization
- Improved candidate retrieval with semantic filtering
- More robust training with proper evaluation metrics
- Enhanced inference with confidence scoring
- Better error handling and logging
"""

import os
import json
import re
import logging
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import accuracy_score, classification_report
from transformers import TrainingArguments, Trainer, EarlyStoppingCallback
from sentence_transformers import SentenceTransformer

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# GPU setup
os.environ["CUDA_VISIBLE_DEVICES"] = os.getenv("GPU_ID", "2")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Unsloth imports
try:
    import unsloth
    from unsloth import FastLanguageModel, is_bfloat16_supported
    UNSLOTH_OK = True
except ImportError as e:
    logger.error(f"Unsloth not available: {e}")
    UNSLOTH_OK = False

# TRL imports
try:
    from trl import SFTTrainer, SFTConfig
    from datasets import Dataset as HFDataset
    TRL_OK = True
except ImportError as e:
    logger.warning(f"TRL/datasets not available, falling back to HF Trainer: {e}")
    TRL_OK = False

@dataclass
class TrainingConfig:
    """Training configuration with improved defaults."""
    # Model
    base_model: str = "unsloth/llama-3-8b-bnb-4bit"
    max_seq_length: int = 8192
    
    # LoRA
    lora_r: int = 32  # Increased for better capacity
    lora_alpha: int = 64  # 2x lora_r for stability
    lora_dropout: float = 0.0  # Keep 0.0 for Unsloth speed optimization
    lora_target_modules: List[str] = None
    
    # Training
    num_epochs: int = 3  # Reduced from 4
    batch_size: int = 1
    eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8  # Reduced from 16 for faster steps
    learning_rate: float = 2e-4  # Increased to compensate for smaller batch
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1  # Use ratio instead of steps
    max_grad_norm: float = 1.0
    
    # Optimization
    lr_scheduler_type: str = "cosine_with_restarts"
    optim: str = "adamw_torch_fused"  # Faster optimizer
    
    # Evaluation and saving
    eval_strategy: str = "steps"
    eval_steps: int = 100  # More frequent evaluation
    save_steps: int = 200
    save_total_limit: int = 2
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"  # Use loss instead of custom accuracy
    greater_is_better: bool = False  # Lower loss is better
    
    # Data
    top_k: int = 12  # Slightly reduced for better quality
    output_dir: str = "./improved_hybrid_medical"
    seed: int = 42
    
    def __post_init__(self):
        if self.lora_target_modules is None:
            self.lora_target_modules = [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"
            ]

class ImprovedCandidateRetriever:
    """Enhanced retriever with better semantic filtering and caching."""
    
    def __init__(self, hcup_mappings_csv: str, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Initializing retriever on {self.device}")
        
        # Load categories with better preprocessing
        self.official_categories = self._load_and_clean_categories(hcup_mappings_csv)
        
        # Use a better sentence encoder
        model_name = "sentence-transformers/all-MiniLM-L12-v2"  # Better than L6
        self.encoder = SentenceTransformer(model_name, device=self.device)
        self.encoder.max_seq_length = 512
        
        # Compute embeddings with progress tracking
        logger.info("Computing category embeddings...")
        self.category_embeddings = self._compute_embeddings()
        logger.info(f"Retriever ready with {len(self.official_categories)} categories")
        
        # Cache for efficiency
        self._embedding_cache = {}
    
    def _load_and_clean_categories(self, csv_path: str) -> List[str]:
        """Load and clean CCS categories with better preprocessing."""
        df = pd.read_csv(csv_path)
        categories = []
        
        for _, row in df.iterrows():
            cat = row.get('hcup_primary_description', '') or row.get('category_description', '')
            if pd.notna(cat) and str(cat).strip():
                # Clean and normalize
                clean_cat = str(cat).strip()
                clean_cat = re.sub(r'\s+', ' ', clean_cat)  # Normalize whitespace
                clean_cat = clean_cat.replace('_', ' ')  # Replace underscores
                if len(clean_cat) > 3:  # Filter very short categories
                    categories.append(clean_cat)
        
        # Remove duplicates while preserving order
        seen = set()
        unique_categories = []
        for cat in categories:
            if cat.lower() not in seen:
                seen.add(cat.lower())
                unique_categories.append(cat)
        
        return sorted(unique_categories)
    
    def _compute_embeddings(self) -> np.ndarray:
        """Compute embeddings with better batching."""
        embeddings = self.encoder.encode(
            self.official_categories,
            batch_size=32,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True
        )
        return embeddings
    
    def get_candidates(self, clinical_text: str, top_k: int = 12) -> List[str]:
        """Get candidates with improved semantic filtering."""
        if not clinical_text:
            return self.official_categories[:top_k]
        
        # Clean and preprocess text
        clean_text = self._preprocess_clinical_text(clinical_text)
        
        # Check cache first
        cache_key = hash(clean_text)
        if cache_key in self._embedding_cache:
            text_embedding = self._embedding_cache[cache_key]
        else:
            text_embedding = self.encoder.encode(
                [clean_text], 
                normalize_embeddings=True, 
                convert_to_numpy=True
            )
            self._embedding_cache[cache_key] = text_embedding
        
        # Compute similarities
        similarities = cosine_similarity(text_embedding, self.category_embeddings).flatten()
        
        # Get top candidates with minimum similarity threshold
        top_indices = np.argsort(similarities)[::-1]
        candidates = []
        min_similarity = 0.1  # Minimum semantic similarity
        
        for idx in top_indices:
            if len(candidates) >= top_k:
                break
            if similarities[idx] >= min_similarity:
                candidates.append(self.official_categories[idx])
        
        # Fill remaining slots if needed
        while len(candidates) < top_k and len(candidates) < len(self.official_categories):
            for cat in self.official_categories:
                if cat not in candidates:
                    candidates.append(cat)
                    break
        
        return candidates[:top_k]
    
    def _preprocess_clinical_text(self, text: str) -> str:
        """Better text preprocessing for retrieval."""
        # Remove formatting
        clean_text = text.replace("**", "").replace("|", " ")
        clean_text = re.sub(r'\*+', ' ', clean_text)
        
        # Extract key medical terms (simple approach)
        # Remove very common non-informative words
        stop_patterns = [
            r'\b(patient|pt|the|and|or|with|was|were|is|are|have|has|had)\b',
            r'\b(admission|hospital|day|days|weeks|months|years)\b'
        ]
        for pattern in stop_patterns:
            clean_text = re.sub(pattern, ' ', clean_text, flags=re.IGNORECASE)
        
        # Normalize whitespace
        clean_text = re.sub(r'\s+', ' ', clean_text).strip()
        
        # Truncate if too long for encoder
        if len(clean_text) > 2000:  # Rough character limit
            clean_text = clean_text[:2000]
        
        return clean_text

class OptimizedTrainingDataset(Dataset):
    """Fast dataset with cached prompts and minimal overhead."""
    
    def __init__(self, data_items: List[Dict], retriever: ImprovedCandidateRetriever,
                 tokenizer, config: TrainingConfig):
        self.tokenizer = tokenizer
        self.config = config
        
        # Pre-compute all prompts and tokenize once (much faster)
        logger.info("Pre-computing and tokenizing prompts...")
        self.encoded_data = []
        
        for item in data_items:
            # Build prompt
            clinical_text = item["clinical_text"]
            target = item["target"]
            candidates = retriever.get_candidates(clinical_text, top_k=config.top_k)
            
            if target not in candidates:
                candidates = candidates[:-1] + [target]
            
            # Deterministic shuffle
            seed = hash(str(item.get("hadm_id", 0))) % 2**32
            rng = np.random.RandomState(seed)
            indices = np.arange(len(candidates))
            rng.shuffle(indices)
            shuffled_candidates = [candidates[i] for i in indices]
            correct_pos = shuffled_candidates.index(target) + 1
            
            # Build prompt
            system_msg = "You are a medical expert. Analyze the clinical case and select the most appropriate primary diagnosis."
            user_msg = f"CLINICAL CASE:\n{clinical_text}\n\nOPTIONS:"
            for i, diagnosis in enumerate(shuffled_candidates, 1):
                user_msg += f"\n{i}. {diagnosis}"
            user_msg += f"\n\nSelect the number (1-{len(shuffled_candidates)}):"
            
            prompt = (
                "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                f"{system_msg}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
                f"{user_msg}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
                f"{correct_pos}<|eot_id|>"
            )
            
            # Tokenize once
            encoding = tokenizer(
                prompt,
                truncation=True,
                max_length=config.max_seq_length,
                padding="max_length",
                return_tensors="pt"
            )
            
            self.encoded_data.append({
                "input_ids": encoding["input_ids"].squeeze(0),
                "attention_mask": encoding["attention_mask"].squeeze(0)
            })
        
        logger.info(f"Pre-computed {len(self.encoded_data)} training samples")
    
    def __len__(self):
        return len(self.encoded_data)
    
    def __getitem__(self, idx):
        data = self.encoded_data[idx]
        return {
            "input_ids": data["input_ids"],
            "attention_mask": data["attention_mask"], 
            "labels": data["input_ids"].clone()
        }

class ImprovedTrainer:
    """Enhanced trainer with better metrics and evaluation."""
    
    def __init__(self, config: TrainingConfig, hcup_mappings_csv: str):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.retriever = ImprovedCandidateRetriever(hcup_mappings_csv, device=self.device)
        self.model = None
        self.tokenizer = None
        
        # Create output directory
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Trainer initialized on {self.device}")
    
    def load_model(self) -> bool:
        """Load model with improved configuration."""
        if not UNSLOTH_OK:
            logger.error("Unsloth is required")
            return False
        
        try:
            logger.info(f"Loading {self.config.base_model}...")
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=self.config.base_model,
                max_seq_length=self.config.max_seq_length,
                dtype=None,
                load_in_4bit=True,
                device_map={"": 0}
            )
            
            # Configure tokenizer
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            self.tokenizer.padding_side = "right"
            self.tokenizer.model_max_length = self.config.max_seq_length
            
            # Apply LoRA with improved settings
            self.model = FastLanguageModel.get_peft_model(
                self.model,
                r=self.config.lora_r,
                target_modules=self.config.lora_target_modules,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=self.config.seed,
                use_rslora=False,
                loftq_config=None
            )
            
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in self.model.parameters())
            logger.info(f"Trainable parameters: {trainable_params:,} ({trainable_params/total_params*100:.2f}%)")
            
            return True
            
        except Exception as e:
            logger.error(f"Model loading failed: {e}")
            return False
    
    def load_datasets(self, train_file: str, val_file: str):
        """Load datasets with improved preprocessing."""
        logger.info("Loading datasets...")
        
        try:
            with open(train_file, 'r', encoding='utf-8') as f:
                train_data = json.load(f)
            with open(val_file, 'r', encoding='utf-8') as f:
                val_data = json.load(f)
            
            logger.info(f"Loaded {len(train_data)} train, {len(val_data)} val samples")
            
            # Create datasets
            if TRL_OK:
                # For TRL, still need to build text prompts but much simpler
                train_prompts = []
                val_prompts = []
                
                # Simplified prompt building for TRL
                for item in train_data:
                    clinical_text = item["clinical_text"]
                    target = item["target"]
                    candidates = self.retriever.get_candidates(clinical_text, top_k=self.config.top_k)
                    
                    if target not in candidates:
                        candidates = candidates[:-1] + [target]
                    
                    # Simple deterministic shuffle
                    seed = hash(str(item.get("hadm_id", 0))) % 2**32
                    rng = np.random.RandomState(seed)
                    rng.shuffle(candidates)
                    correct_pos = candidates.index(target) + 1
                    
                    # Minimal prompt
                    options_text = "\n".join([f"{i}. {c}" for i, c in enumerate(candidates, 1)])
                    prompt = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nSelect the diagnosis.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{clinical_text}\n\n{options_text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{correct_pos}<|eot_id|>"
                    train_prompts.append({"text": prompt})
                
                # Same for validation but smaller sample
                for item in val_data[:500]:  # Limit val size for speed
                    clinical_text = item["clinical_text"]
                    target = item["target"]
                    candidates = self.retriever.get_candidates(clinical_text, top_k=self.config.top_k)
                    
                    if target not in candidates:
                        candidates = candidates[:-1] + [target]
                    
                    seed = hash(str(item.get("hadm_id", 0))) % 2**32
                    rng = np.random.RandomState(seed)
                    rng.shuffle(candidates)
                    correct_pos = candidates.index(target) + 1
                    
                    options_text = "\n".join([f"{i}. {c}" for i, c in enumerate(candidates, 1)])
                    prompt = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nSelect the diagnosis.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{clinical_text}\n\n{options_text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{correct_pos}<|eot_id|>"
                    val_prompts.append({"text": prompt})
                
                train_dataset = HFDataset.from_list(train_prompts)
                val_dataset = HFDataset.from_list(val_prompts)
            else:
                # Use optimized PyTorch datasets
                train_dataset = OptimizedTrainingDataset(train_data, self.retriever, self.tokenizer, self.config)
                val_dataset = OptimizedTrainingDataset(val_data[:500], self.retriever, self.tokenizer, self.config)  # Smaller val set
            
            return train_dataset, val_dataset
            
        except Exception as e:
            logger.error(f"Dataset loading failed: {e}")
            return None, None
    
    def compute_metrics(self, eval_pred):
        """Compute custom accuracy metric."""
        predictions, labels = eval_pred
        
        # Find the assistant responses (after the last assistant token)
        assistant_token_id = self.tokenizer.encode("<|start_header_id|>assistant<|end_header_id|>")[-1]
        
        correct = 0
        total = 0
        
        for pred_ids, label_ids in zip(predictions, labels):
            # Find where assistant response starts
            try:
                assistant_start = -1
                for i in range(len(pred_ids) - 1, -1, -1):
                    if pred_ids[i] == assistant_token_id:
                        assistant_start = i + 1
                        break
                
                if assistant_start > 0 and assistant_start < len(pred_ids):
                    # Get predicted tokens after assistant header
                    pred_response = pred_ids[assistant_start:]
                    true_response = label_ids[assistant_start:]
                    
                    # Compare first few tokens (the number)
                    if len(pred_response) > 0 and len(true_response) > 0:
                        correct += int(pred_response[0] == true_response[0])
                        total += 1
                        
            except Exception:
                continue
        
        return {"accuracy": correct / max(total, 1)}
    
    def train(self, train_dataset, val_dataset):
        """Train with improved configuration."""
        logger.info("Starting training...")
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=self.config.output_dir,
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.batch_size,
            per_device_eval_batch_size=self.config.eval_batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            warmup_ratio=self.config.warmup_ratio,
            max_grad_norm=self.config.max_grad_norm,
            
            # Optimization
            optim=self.config.optim,
            lr_scheduler_type=self.config.lr_scheduler_type,
            
            # Evaluation
            eval_strategy=self.config.eval_strategy,
            eval_steps=self.config.eval_steps,
            save_steps=self.config.save_steps,
            save_total_limit=self.config.save_total_limit,
            load_best_model_at_end=self.config.load_best_model_at_end,
            metric_for_best_model=self.config.metric_for_best_model,
            greater_is_better=self.config.greater_is_better,
            
            # Hardware optimization
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            dataloader_pin_memory=False,
            dataloader_num_workers=0,  # Avoid multiprocessing issues
            
            # Misc
            logging_steps=10,
            save_safetensors=True,
            remove_unused_columns=False,
            report_to=[],
            seed=self.config.seed,
        )
        
        # Choose trainer
        if TRL_OK:
            from trl import SFTTrainer
            trainer = SFTTrainer(
                model=self.model,
                tokenizer=self.tokenizer,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
                args=training_args,
                packing=False,
                max_seq_length=self.config.max_seq_length,
                dataset_text_field="text",
                # Remove compute_metrics for TRL - it doesn't work properly
            )
        else:
            trainer = Trainer(
                model=self.model,
                tokenizer=self.tokenizer,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
                args=training_args,
                compute_metrics=self.compute_metrics,
                callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
            )
        
        # Train
        try:
            train_result = trainer.train()
            logger.info(f"Training completed. Final loss: {train_result.training_loss:.4f}")
        except Exception as e:
            logger.error(f"Training failed: {e}")
            return None
        
        # Save final model
        final_dir = Path(self.config.output_dir) / "final_model"
        trainer.save_model(final_dir)
        self.tokenizer.save_pretrained(final_dir)
        logger.info(f"Model saved to {final_dir}")
        
        # Final evaluation
        try:
            eval_results = trainer.evaluate()
            logger.info(f"Final evaluation: {eval_results}")
        except Exception as e:
            logger.warning(f"Final evaluation failed: {e}")
        
        return trainer
    
    def run_pipeline(self, train_file: str, val_file: str) -> bool:
        """Run complete training pipeline."""
        logger.info("Starting improved hybrid medical training")
        
        if not self.load_model():
            return False
        
        train_ds, val_ds = self.load_datasets(train_file, val_file)
        if train_ds is None:
            return False
        
        trainer = self.train(train_ds, val_ds)
        return trainer is not None

def main():
    """Main training function."""
    config = TrainingConfig(
        base_model="unsloth/llama-3-8b-bnb-4bit",
        max_seq_length=8192,
        output_dir="./improved_hybrid_medical",
        num_epochs=4,
        batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=1e-4,
        top_k=12,
    )
    
    logger.info("Starting improved hybrid medical training")
    logger.info(f"Config: {config}")
    
    trainer = ImprovedTrainer(
        config=config,
        hcup_mappings_csv="final_hcup_mappings.csv"  # Update this path
    )
    
    success = trainer.run_pipeline(
        train_file="./medical_datasets1/train_dataset.json",
        val_file="./medical_datasets1/val_dataset.json"
    )
    
    return success

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)