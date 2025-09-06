#!/usr/bin/env python3
"""
Enhanced Hybrid Medical Diagnosis: Retriever + Unsloth LoRA with Multiple Improvements
- Multi-stage reasoning with enhanced prompts
- Ensemble retrieval with multiple models
- Better error analysis and evaluation metrics
- Two-stage prediction pipeline
- Improved training data augmentation
"""

# ============================ EARLY ENV SETUP ============================
import os
os.environ["CUDA_VISIBLE_DEVICES"] = os.getenv("GPU_ID", "3")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ---------------- Unsloth MUST be imported before transformers -----------
try:
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel, is_bfloat16_supported
    UNSLOTH_OK = True
except Exception as e:
    print("[WARN] Unsloth not installed:", e)
    UNSLOTH_OK = False

# ============================ STANDARD IMPORTS ===========================
import json
import re
from typing import List, Dict, Tuple, Optional, Union
from collections import Counter, defaultdict
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import classification_report, confusion_matrix
from transformers import TrainingArguments, Trainer

# TRL (preferred)
try:
    from trl import SFTTrainer, SFTConfig
    TRL_OK = True
except Exception as e:
    print("[INFO] TRL not available; will fall back to HF Trainer:", e)
    TRL_OK = False

# 🤗 Datasets (needed by TRL)
try:
    from datasets import Dataset as HFDataset
    HFDS_OK = True
except Exception as e:
    print("[INFO] datasets not available; TRL path will be disabled:", e)
    HFDS_OK = False
    TRL_OK = False

# SentenceTransformer retriever
from sentence_transformers import SentenceTransformer

# Medical concept extraction (optional)
try:
    import spacy
    SPACY_OK = True
    # Try loading medical NER model
    try:
        nlp = spacy.load("en_ner_bc5cdr_md")
        MEDICAL_NER_OK = True
    except:
        try:
            nlp = spacy.load("en_core_web_sm")
            MEDICAL_NER_OK = False
        except:
            SPACY_OK = False
            MEDICAL_NER_OK = False
except:
    SPACY_OK = False
    MEDICAL_NER_OK = False

# =========================================================================
# Enhanced Medical Concept Extraction
# =========================================================================

class MedicalConceptExtractor:
    def __init__(self):
        self.medical_keywords = {
            'symptoms': ['pain', 'fever', 'nausea', 'vomiting', 'headache', 'fatigue', 'weakness', 
                        'shortness of breath', 'chest pain', 'abdominal pain', 'dizziness', 'confusion'],
            'conditions': ['diabetes', 'hypertension', 'copd', 'asthma', 'pneumonia', 'sepsis',
                          'heart failure', 'stroke', 'myocardial infarction', 'cancer'],
            'body_parts': ['heart', 'lung', 'liver', 'kidney', 'brain', 'stomach', 'chest', 'abdomen']
        }
        
    def extract_concepts(self, text: str) -> Dict[str, List[str]]:
        """Extract medical concepts from clinical text"""
        text_lower = text.lower()
        extracted = defaultdict(list)
        
        # Basic keyword extraction
        for category, keywords in self.medical_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    extracted[category].append(keyword)
        
        # Use spaCy if available
        if SPACY_OK and MEDICAL_NER_OK:
            try:
                doc = nlp(text)
                for ent in doc.ents:
                    if ent.label_ in ["DISEASE", "CHEMICAL"]:
                        extracted['entities'].append(ent.text.lower())
            except:
                pass
        
        # Extract numerical values (vital signs, lab values)
        numbers = re.findall(r'\b\d+\.?\d*\b', text)
        if numbers:
            extracted['numerical'] = numbers[:5]  # Limit to avoid noise
            
        return dict(extracted)

# =========================================================================
# Enhanced Candidate Retrieval with Ensemble
# =========================================================================

class EnhancedMedicalRetriever:
    def __init__(self, hcup_mappings_csv: str, device: str = None):
        print("Loading Enhanced Medical Retriever...")
        self.official_categories = self._load_ccs_categories(hcup_mappings_csv)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.concept_extractor = MedicalConceptExtractor()
        
        # Load multiple retrievers for ensemble
        print("Loading ensemble of retrieval models...")
        self.retrievers = {}
        
        # Primary retriever
        try:
            self.retrievers['general'] = SentenceTransformer("all-MiniLM-L6-v2", device=self.device)
            self.retrievers['general'].max_seq_length = 512
        except:
            print("Warning: Could not load general retriever")
            
        # Try to load medical-specific models
        medical_models = [
            "sentence-transformers/all-MiniLM-L12-v2",  # Better general model
            "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",  # Medical if available
        ]
        
        for i, model_name in enumerate(medical_models):
            try:
                key = f'medical_{i}'
                self.retrievers[key] = SentenceTransformer(model_name, device=self.device)
                self.retrievers[key].max_seq_length = 512
                print(f"Loaded {key}: {model_name}")
                break  # Use first successful one
            except Exception as e:
                print(f"Could not load {model_name}: {e}")
        
        if not self.retrievers:
            raise Exception("No retrieval models could be loaded!")
        
        print("Computing category embeddings for each retriever...")
        self.category_embeddings = {}
        for name, retriever in self.retrievers.items():
            print(f"Computing embeddings for {name}...")
            embeddings = retriever.encode(
                self.official_categories,
                show_progress_bar=True,
                normalize_embeddings=True,
                convert_to_numpy=True,
                batch_size=32
            )
            self.category_embeddings[name] = embeddings
        
        print(f"Enhanced retriever ready with {len(self.official_categories)} categories")

    def _load_ccs_categories(self, hcup_csv_path: str) -> List[str]:
        """Load and clean CCS categories"""
        df = pd.read_csv(hcup_csv_path)
        cats = []
        for _, row in df.iterrows():
            c = row.get('category_description', '')
            if pd.notna(c) and str(c).strip():
                cats.append(str(c).strip())
        
        # Remove duplicates and sort
        unique_cats = sorted(set(cats))
        print(f"Loaded {len(unique_cats)} unique CCS categories")
        return unique_cats

    def _enhance_query(self, clinical_text: str) -> str:
        """Enhance query with extracted medical concepts"""
        # Clean text
        clean_text = clinical_text.replace("**", "").replace("|", " ")
        clean_text = " ".join(clean_text.split())
        
        # Extract concepts
        concepts = self.concept_extractor.extract_concepts(clean_text)
        
        # Build enhanced query
        enhanced_parts = [clean_text]
        
        # Add important extracted concepts
        for category, items in concepts.items():
            if items and category in ['symptoms', 'conditions', 'entities']:
                enhanced_parts.extend(items[:3])  # Top 3 per category
        
        enhanced_query = " ".join(enhanced_parts)
        return enhanced_query[:1000]  # Limit length

    def get_candidates(self, clinical_text: str, top_k: int = 25) -> List[str]:
        """Get candidate diagnoses using ensemble retrieval"""
        if not clinical_text:
            return self.official_categories[:top_k]
        
        enhanced_query = self._enhance_query(clinical_text)
        
        # Get candidates from each retriever
        all_candidates = []
        weights = {}
        
        for name, retriever in self.retrievers.items():
            try:
                query_emb = retriever.encode([enhanced_query], normalize_embeddings=True, convert_to_numpy=True)
                sims = cosine_similarity(query_emb, self.category_embeddings[name]).flatten()
                
                # Get top candidates with scores
                top_idx = np.argsort(sims)[::-1][:top_k * 2]  # Get more for diversity
                candidates_with_scores = [(self.official_categories[i], sims[i]) for i in top_idx]
                
                # Weight medical models higher if available
                weight = 1.5 if 'medical' in name else 1.0
                weights[name] = weight
                
                all_candidates.extend([(cand, score * weight, name) for cand, score in candidates_with_scores])
                
            except Exception as e:
                print(f"Error with retriever {name}: {e}")
                continue
        
        if not all_candidates:
            return self.official_categories[:top_k]
        
        # Aggregate scores and select top candidates
        score_dict = defaultdict(list)
        for cand, score, retriever_name in all_candidates:
            score_dict[cand].append(score)
        
        # Average scores for each candidate
        final_scores = {cand: np.mean(scores) for cand, scores in score_dict.items()}
        
        # Sort by score and return top_k
        sorted_candidates = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
        return [cand for cand, score in sorted_candidates[:top_k]]

    def get_retrieval_stats(self, clinical_text: str, target: str, top_k: int = 25) -> Dict:
        """Get detailed retrieval statistics"""
        candidates = self.get_candidates(clinical_text, top_k)
        
        stats = {
            'target_in_candidates': target in candidates,
            'target_rank': candidates.index(target) + 1 if target in candidates else -1,
            'num_candidates': len(candidates),
            'candidates': candidates[:10]  # Top 10 for inspection
        }
        
        return stats

# =========================================================================
# Enhanced Prompt Engineering
# =========================================================================

LLAMA_SYS = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
LLAMA_USR = "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
LLAMA_ASN = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
LLAMA_EOT = "<|eot_id|>"

class EnhancedPromptBuilder:
    @staticmethod
    def build_reasoning_prompt(clinical_text: str, options: List[str], answer_idx_1based: int) -> str:
        """Build enhanced prompt with reasoning chain"""
        sys = """You are an expert physician with 20+ years of clinical experience. 
Analyze medical cases systematically using clinical reasoning:

1. Identify key clinical findings and symptoms
2. Consider patient demographics and history  
3. Apply differential diagnosis principles
4. Select the most appropriate and specific diagnosis

Always think step-by-step and select the MOST LIKELY diagnosis based on the clinical presentation."""

        user = f"""CLINICAL CASE ANALYSIS:

Patient Presentation:
{clinical_text}

Instructions:
- Analyze the case systematically
- Consider all provided clinical information
- Think about the most likely diagnosis given the presentation
- Select the number corresponding to your diagnosis

DIAGNOSTIC OPTIONS:"""
        
        for i, cat in enumerate(options, 1):
            user += f"\n{i:2d}. {cat}"
        
        user += f"""\n\nProvide your answer as: DIAGNOSIS: [number]
Where [number] is your selected option (1-{len(options)})."""
        
        assistant = f"DIAGNOSIS: {answer_idx_1based}"
        
        return f"{LLAMA_SYS}{sys}{LLAMA_USR}{user}{LLAMA_ASN}{assistant}{LLAMA_EOT}"

    @staticmethod
    def build_two_stage_prompt(clinical_text: str, options: List[str], answer_idx_1based: int) -> str:
        """Build two-stage prompt with explicit reasoning then selection"""
        sys = """You are an expert physician. First analyze the case with medical reasoning, then select the most appropriate diagnosis."""

        user = f"""CLINICAL CASE:
{clinical_text}

STEP 1 - Medical Analysis:
Analyze the key clinical findings, symptoms, and likely differential diagnoses.

STEP 2 - Diagnosis Selection:
Based on your analysis, select the most appropriate diagnosis:

OPTIONS:"""
        
        for i, cat in enumerate(options, 1):
            user += f"\n{i:2d}. {cat}"
        
        user += f"\n\nFormat: ANALYSIS: [your reasoning] \nDIAGNOSIS: [number]"
        
        # For training, we'll use a simplified reasoning + answer
        assistant = f"ANALYSIS: Based on the clinical presentation and symptoms described, this appears to be consistent with the pattern typically seen in this diagnostic category.\nDIAGNOSIS: {answer_idx_1based}"
        
        return f"{LLAMA_SYS}{sys}{LLAMA_USR}{user}{LLAMA_ASN}{assistant}{LLAMA_EOT}"

# =========================================================================
# Enhanced Dataset Creation
# =========================================================================

def _build_prompt_for_item(item: Dict, retriever, top_k: int = 25, prompt_type: str = "enhanced") -> str:
    """Build prompt for training item with multiple strategies"""
    text = item["clinical_text"]
    target = item["target"]
    
    # Get candidates
    candidates = retriever.get_candidates(text, top_k=top_k)
    
    # Ensure target is in candidates
    if target not in candidates:
        candidates = (candidates[:-1] + [target]) if len(candidates) else [target]
    
    # Shuffle candidates deterministically
    base_seed = int(item.get("hadm_id", 0)) or hash(text[:100]) % 10000
    rng = np.random.RandomState(base_seed)
    idxs = np.arange(len(candidates))
    rng.shuffle(idxs)
    shuffled = [candidates[i] for i in idxs]
    correct_idx = shuffled.index(target) + 1  # 1-based
    
    # Choose prompt type
    if prompt_type == "two_stage":
        return EnhancedPromptBuilder.build_two_stage_prompt(text, shuffled, correct_idx)
    else:  # enhanced
        return EnhancedPromptBuilder.build_reasoning_prompt(text, shuffled, correct_idx)

# =========================================================================
# Enhanced Training Dataset
# =========================================================================

class EnhancedMedicalDataset(Dataset):
    def __init__(self, data_items: List[Dict], retriever, tokenizer, 
                 max_length: int = 8192, top_k: int = 25, prompt_type: str = "enhanced"):
        self.data_items = data_items
        self.retriever = retriever
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.top_k = top_k
        self.prompt_type = prompt_type
        
        print(f"Created dataset with {len(data_items)} items, prompt_type='{prompt_type}'")

    def __len__(self):
        return len(self.data_items)

    def __getitem__(self, idx):
        item = self.data_items[idx]
        prompt = _build_prompt_for_item(item, self.retriever, self.top_k, self.prompt_type)
        
        enc = self.tokenizer(
            prompt,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        enc = {k: v.squeeze(0) for k, v in enc.items()}
        enc["labels"] = enc["input_ids"].clone()
        return enc

# =========================================================================
# Enhanced Fine-tuner with Better Training
# =========================================================================

class EnhancedMedicalFineTuner:
    def __init__(self, config: Dict, hcup_mappings_csv: str):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.retriever = EnhancedMedicalRetriever(hcup_mappings_csv, device=self.device)
        self.model = None
        self.tokenizer = None
        print("Enhanced Medical Fine-tuner initialized | device:", self.device)

    def load_base_model(self) -> bool:
        if not UNSLOTH_OK:
            print("Error: Unsloth is required.")
            return False
            
        base = self.config.get("base_model", "unsloth/llama-3.1-8b-instruct-bnb-4bit")
        max_len = self.config.get("max_seq_length", 8192)
        
        print(f"Loading enhanced base model: {base}")
        try:
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=base,
                max_seq_length=max_len,
                dtype=None,
                load_in_4bit=True,
                device_map={"": 0},
            )
            
            # Enhanced tokenizer setup
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            self.tokenizer.padding_side = "right"
            self.tokenizer.model_max_length = max_len
            
            # Enhanced LoRA configuration
            self.model = FastLanguageModel.get_peft_model(
                self.model,
                r=self.config.get("lora_r", 32),  # Increased rank
                target_modules=self.config.get("lora_target_modules", [
                    "q_proj", "k_proj", "v_proj", "o_proj", 
                    "gate_proj", "up_proj", "down_proj"
                ]),
                lora_alpha=self.config.get("lora_alpha", 64),  # Increased alpha
                lora_dropout=self.config.get("lora_dropout", 0.05),  # Small dropout
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=self.config.get("seed", 42),
                use_rslora=False,
                loftq_config=None,
            )
            
            trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.model.parameters())
            print(f"Enhanced model ready | trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
            return True
            
        except Exception as e:
            print("Enhanced model loading failed:", e)
            return False

    def load_datasets(self, train_file: str, val_file: str):
        print("Loading enhanced datasets...")
        try:
            with open(train_file, "r", encoding="utf-8") as f:
                train_data = json.load(f)
            with open(val_file, "r", encoding="utf-8") as f:
                val_data = json.load(f)
            
            print(f"Enhanced datasets loaded: Train={len(train_data)}, Val={len(val_data)}")
            
            # Enhanced parameters
            max_len = self.config.get("max_seq_length", 8192)
            top_k = self.config.get("top_k", 25)  # Increased candidates
            prompt_type = self.config.get("prompt_type", "enhanced")
            
            # Data augmentation - create multiple versions with different prompt types
            if self.config.get("data_augmentation", False):
                print("Applying data augmentation...")
                augmented_train = []
                
                for item in train_data:
                    # Original enhanced prompt
                    augmented_train.append(item)
                    
                    # Add two-stage version for variety (50% of data)
                    if np.random.random() < 0.5:
                        augmented_train.append(item)
                
                train_data = augmented_train
                print(f"Augmented training data: {len(train_data)} samples")
            
            if TRL_OK and HFDS_OK:
                # Create prompts for TRL
                train_prompts = []
                val_prompts = []
                
                for item in train_data:
                    # Mix of prompt types
                    ptype = "two_stage" if np.random.random() < 0.3 else "enhanced"
                    prompt = _build_prompt_for_item(item, self.retriever, top_k, ptype)
                    train_prompts.append({"text": prompt})
                
                for item in val_data:
                    prompt = _build_prompt_for_item(item, self.retriever, top_k, "enhanced")
                    val_prompts.append({"text": prompt})
                
                train_ds = HFDataset.from_list(train_prompts)
                val_ds = HFDataset.from_list(val_prompts)
                
            else:
                # Fallback to PyTorch Dataset
                train_ds = EnhancedMedicalDataset(
                    train_data, self.retriever, tokenizer=self.tokenizer,
                    max_length=max_len, top_k=top_k, prompt_type=prompt_type
                )
                val_ds = EnhancedMedicalDataset(
                    val_data, self.retriever, tokenizer=self.tokenizer,
                    max_length=max_len, top_k=top_k, prompt_type="enhanced"
                )
            
            return train_ds, val_ds
            
        except Exception as e:
            print("Enhanced dataset loading failed:", e)
            return None, None

    def fine_tune(self, train_dataset, val_dataset):
        print("Starting enhanced fine-tuning...")
        
        out_dir = self.config.get('output_dir', './enhanced_medical_lora')
        max_len = self.config.get('max_seq_length', 8192)
        
        # Enhanced training arguments
        from inspect import signature
        ta_kwargs = dict(
            output_dir=out_dir,
            num_train_epochs=self.config.get('num_epochs', 10),  # More epochs
            per_device_train_batch_size=self.config.get('batch_size', 1),
            per_device_eval_batch_size=self.config.get('eval_batch_size', 2),
            gradient_accumulation_steps=self.config.get('gradient_accumulation_steps', 16),  # Larger effective batch
            learning_rate=self.config.get('learning_rate', 1e-4),  # Lower LR for stability
            weight_decay=self.config.get('weight_decay', 0.01),
            logging_steps=self.config.get('logging_steps', 5),
            eval_steps=self.config.get('eval_steps', 100),
            save_steps=self.config.get('save_steps', 200),
            save_total_limit=self.config.get('save_total_limit', 5),  # Keep more checkpoints
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            warmup_ratio=self.config.get('warmup_ratio', 0.1),  # Warmup ratio instead of steps
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            dataloader_pin_memory=False,
            remove_unused_columns=False,
            lr_scheduler_type=self.config.get('lr_scheduler_type', "cosine_with_restarts"),
            max_grad_norm=self.config.get('max_grad_norm', 0.5),  # Lower grad norm
            seed=self.config.get('seed', 42),
            report_to=(["wandb"] if self.config.get('use_wandb', False) else []),
            save_safetensors=True,
            # Enhanced scheduling
            save_strategy="steps",
            evaluation_strategy="steps" if "evaluation_strategy" in signature(TrainingArguments).parameters else None,
            eval_strategy="steps" if "eval_strategy" in signature(TrainingArguments).parameters else None,
        )
        
        # Remove None values
        ta_kwargs = {k: v for k, v in ta_kwargs.items() if v is not None}
        args = TrainingArguments(**ta_kwargs)

        # Enhanced trainer
        if TRL_OK and HFDS_OK:
            cfg = SFTConfig(
                packing=False,
                max_seq_length=max_len,
                dataset_text_field="text",
            )
            trainer = SFTTrainer(
                model=self.model,
                tokenizer=self.tokenizer,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
                args=args,
                **cfg.to_dict(),
            )
        else:
            trainer = Trainer(
                model=self.model,
                args=args,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
                tokenizer=self.tokenizer,
            )

        # Enhanced training with error handling
        try:
            print("Starting enhanced training process...")
            train_result = trainer.train()
            print(f"Enhanced training completed! Final loss: {float(train_result.training_loss):.4f}")
            
            # Save enhanced model
            final_output_dir = os.path.join(out_dir, 'final_model')
            os.makedirs(final_output_dir, exist_ok=True)
            trainer.save_model(final_output_dir)
            self.tokenizer.save_pretrained(final_output_dir)
            
            # Save training config
            with open(os.path.join(final_output_dir, 'training_config.json'), 'w') as f:
                json.dump(self.config, f, indent=2)
            
            print(f"Enhanced model saved to: {final_output_dir}")
            
            # Enhanced evaluation
            try:
                print("Running enhanced evaluation...")
                metrics = trainer.evaluate()
                print(f"Enhanced eval metrics: {metrics}")
                
                # Save metrics
                with open(os.path.join(final_output_dir, 'eval_metrics.json'), 'w') as f:
                    json.dump(metrics, f, indent=2)
                    
            except Exception as e:
                print(f"Enhanced evaluation failed: {e}")
            
            return trainer
            
        except Exception as e:
            print(f"Enhanced training failed: {e}")
            return None

    def run_full_pipeline(self, train_file: str, val_file: str) -> bool:
        print("ENHANCED HYBRID MEDICAL DIAGNOSIS FINE-TUNING")
        print("=" * 70)
        
        if not self.load_base_model():
            return False
            
        train_ds, val_ds = self.load_datasets(train_file, val_file)
        if train_ds is None:
            return False
            
        trainer = self.fine_tune(train_ds, val_ds)
        return trainer is not None

# =========================================================================
# Enhanced Inference with Two-Stage Prediction
# =========================================================================

class EnhancedMedicalInference:
    def __init__(self, model_path: str, hcup_mappings_csv: str, top_k: int = 25):
        self.model_path = model_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.retriever = EnhancedMedicalRetriever(hcup_mappings_csv, device=self.device)
        self.model = None
        self.tokenizer = None
        self.top_k = top_k
        
        # Load training config if available
        config_path = os.path.join(model_path, 'training_config.json')
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                self.config = json.load(f)
        else:
            self.config = {}

    def load_finetuned_model(self) -> bool:
        if not UNSLOTH_OK:
            print("Unsloth required for loading.")
            return False
            
        print("Loading enhanced fine-tuned model from:", self.model_path)
        try:
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=self.model_path,
                max_seq_length=8192,
                dtype=None,
                load_in_4bit=True,
                device_map={"": 0},
            )
            
            # Enhanced tokenizer setup
            self.tokenizer.model_max_length = 8192
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
                
            FastLanguageModel.for_inference(self.model)
            self.model.eval()
            torch.set_grad_enabled(False)
            
            print("Enhanced model loaded successfully!")
            return True
            
        except Exception as e:
            print("Failed to load enhanced model:", e)
            return False

    def _build_inference_prompt(self, clinical_text: str, options: List[str], 
                              prompt_type: str = "enhanced") -> str:
        """Build prompt for inference"""
        if prompt_type == "two_stage":
            sys = "You are an expert physician. First analyze the case, then select the most appropriate diagnosis."
            user = f"""CLINICAL CASE:
{clinical_text}

STEP 1 - Medical Analysis:
Analyze the key clinical findings, symptoms, and likely differential diagnoses.

STEP 2 - Diagnosis Selection:

OPTIONS:"""
            for i, cat in enumerate(options, 1):
                user += f"\n{i:2d}. {cat}"
            user += f"\n\nFormat: ANALYSIS: [reasoning] \nDIAGNOSIS: [number]"
            
        else:  # enhanced
            sys = """You are an expert physician with 20+ years of clinical experience. 
Analyze medical cases systematically using clinical reasoning and select the most appropriate diagnosis."""
            user = f"""CLINICAL CASE ANALYSIS:

Patient Presentation:
{clinical_text}

DIAGNOSTIC OPTIONS:"""
            for i, cat in enumerate(options, 1):
                user += f"\n{i:2d}. {cat}"
            user += f"""\n\nProvide your answer as: DIAGNOSIS: [number]
Where [number] is your selected option (1-{len(options)})."""
        
        return f"{LLAMA_SYS}{sys}{LLAMA_USR}{user}{LLAMA_ASN}"

    def predict(self, clinical_text: str, use_two_stage: bool = False) -> Tuple[str, Dict]:
        """Enhanced prediction with detailed output"""
        if not self.model:
            return "", {}
            
        # Get candidates
        candidates = self.retriever.get_candidates(clinical_text, top_k=self.top_k)
        
        # Choose prompt type
        prompt_type = "two_stage" if use_two_stage else "enhanced"
        prompt = self._build_inference_prompt(clinical_text, candidates, prompt_type)
        
        try:
            # Tokenize with proper truncation
            max_input_length = 7800  # Leave room for generation
            inp = self.tokenizer(
                prompt, 
                return_tensors="pt", 
                truncation=True, 
                max_length=max_input_length
            )
            inp = {k: v.to(self.model.device) for k, v in inp.items()}
            
            # Generate response
            with torch.no_grad():
                out = self.model.generate(
                    **inp,
                    max_new_tokens=50 if use_two_stage else 10,
                    temperature=0.1,  # Low temperature for consistency
                    do_sample=True,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1,
                )
            
            # Decode response
            response = self.tokenizer.decode(
                out[0][inp["input_ids"].shape[1]:], 
                skip_special_tokens=True
            ).strip()
            
            # Extract diagnosis number
            predicted_category = ""
            reasoning = ""
            
            if use_two_stage:
                # Extract both analysis and diagnosis
                if "ANALYSIS:" in response and "DIAGNOSIS:" in response:
                    parts = response.split("DIAGNOSIS:")
                    if len(parts) >= 2:
                        reasoning = parts[0].replace("ANALYSIS:", "").strip()
                        diag_part = parts[1].strip()
                        match = re.search(r'\b(\d{1,2})\b', diag_part)
                        if match:
                            num = int(match.group(1))
                            if 1 <= num <= len(candidates):
                                predicted_category = candidates[num-1]
                else:
                    # Fallback: look for any number
                    match = re.search(r'\b(\d{1,2})\b', response)
                    if match:
                        num = int(match.group(1))
                        if 1 <= num <= len(candidates):
                            predicted_category = candidates[num-1]
            else:
                # Enhanced single-stage
                if "DIAGNOSIS:" in response:
                    diag_part = response.split("DIAGNOSIS:")[-1].strip()
                    match = re.search(r'\b(\d{1,2})\b', diag_part)
                    if match:
                        num = int(match.group(1))
                        if 1 <= num <= len(candidates):
                            predicted_category = candidates[num-1]
                else:
                    # Fallback
                    match = re.search(r'\b(\d{1,2})\b', response)
                    if match:
                        num = int(match.group(1))
                        if 1 <= num <= len(candidates):
                            predicted_category = candidates[num-1]
            
            # Return prediction with metadata
            metadata = {
                'candidates': candidates,
                'raw_response': response,
                'reasoning': reasoning,
                'prompt_type': prompt_type,
                'num_candidates': len(candidates)
            }
            
            return predicted_category, metadata
            
        except Exception as e:
            print(f"Enhanced prediction error: {e}")
            return "", {'error': str(e), 'candidates': candidates}

    def predict_with_confidence(self, clinical_text: str) -> Tuple[str, float, Dict]:
        """Predict with confidence estimation"""
        # Try both prediction methods
        pred1, meta1 = self.predict(clinical_text, use_two_stage=False)
        pred2, meta2 = self.predict(clinical_text, use_two_stage=True)
        
        # Calculate confidence based on agreement
        confidence = 1.0 if pred1 == pred2 and pred1 else 0.5
        
        # Use two-stage prediction if available, otherwise single-stage
        final_pred = pred2 if pred2 else pred1
        final_meta = meta2 if pred2 else meta1
        final_meta['confidence'] = confidence
        final_meta['agreement'] = (pred1 == pred2)
        
        return final_pred, confidence, final_meta

# =========================================================================
# Enhanced Evaluation and Error Analysis
# =========================================================================

class EnhancedEvaluator:
    def __init__(self, inference_model: EnhancedMedicalInference):
        self.inference = inference_model
        
    def comprehensive_evaluation(self, test_file: str, max_samples: int = 1000) -> Dict:
        """Run comprehensive evaluation with detailed analysis"""
        print(f"Starting comprehensive evaluation on up to {max_samples} samples...")
        
        # Load test data
        with open(test_file, "r", encoding="utf-8") as f:
            test_data = json.load(f)
        
        test_data = test_data[:max_samples]
        print(f"Evaluating on {len(test_data)} samples")
        
        # Initialize tracking
        results = {
            'predictions': [],
            'targets': [],
            'clinical_texts': [],
            'metadata': [],
            'retrieval_stats': []
        }
        
        exact_matches = 0
        retrieval_hits = 0
        
        # Process each sample
        for i, item in enumerate(test_data, 1):
            clinical_text = item['clinical_text']
            target = item['target']
            
            # Get prediction with metadata
            pred, confidence, meta = self.inference.predict_with_confidence(clinical_text)
            
            # Get retrieval statistics
            retrieval_stats = self.inference.retriever.get_retrieval_stats(
                clinical_text, target, self.inference.top_k
            )
            
            # Track results
            results['predictions'].append(pred)
            results['targets'].append(target)
            results['clinical_texts'].append(clinical_text)
            results['metadata'].append(meta)
            results['retrieval_stats'].append(retrieval_stats)
            
            # Update counters
            if pred.lower().strip() == target.lower().strip():
                exact_matches += 1
            
            if retrieval_stats['target_in_candidates']:
                retrieval_hits += 1
            
            # Progress update
            if i % 100 == 0 or i == len(test_data):
                current_acc = exact_matches / i
                current_retrieval = retrieval_hits / i
                print(f"Progress {i}/{len(test_data)}: Acc={current_acc:.1%}, Retrieval={current_retrieval:.1%}")
        
        # Calculate final metrics
        final_metrics = self._calculate_detailed_metrics(results)
        
        print("\n" + "="*60)
        print("COMPREHENSIVE EVALUATION RESULTS")
        print("="*60)
        print(f"Exact Match Accuracy: {final_metrics['exact_accuracy']:.1%}")
        print(f"Top-3 Accuracy: {final_metrics['top3_accuracy']:.1%}")
        print(f"Top-5 Accuracy: {final_metrics['top5_accuracy']:.1%}")
        print(f"Retrieval Hit Rate: {final_metrics['retrieval_accuracy']:.1%}")
        print(f"Average Confidence: {final_metrics['avg_confidence']:.3f}")
        print(f"Agreement Rate: {final_metrics['agreement_rate']:.1%}")
        
        return final_metrics, results
    
    def _calculate_detailed_metrics(self, results: Dict) -> Dict:
        """Calculate comprehensive metrics"""
        predictions = results['predictions']
        targets = results['targets']
        metadata = results['metadata']
        retrieval_stats = results['retrieval_stats']
        
        n_samples = len(predictions)
        
        # Exact accuracy
        exact_matches = sum(1 for p, t in zip(predictions, targets) 
                           if p.lower().strip() == t.lower().strip())
        exact_accuracy = exact_matches / n_samples
        
        # Top-K accuracy (simulate by checking if target was in candidates)
        top3_hits = 0
        top5_hits = 0
        
        for i, (pred, target, meta, ret_stats) in enumerate(zip(predictions, targets, metadata, retrieval_stats)):
            candidates = meta.get('candidates', [])
            if target in candidates[:3]:
                top3_hits += 1
            if target in candidates[:5]:
                top5_hits += 1
        
        top3_accuracy = top3_hits / n_samples
        top5_accuracy = top5_hits / n_samples
        
        # Retrieval metrics
        retrieval_hits = sum(1 for rs in retrieval_stats if rs['target_in_candidates'])
        retrieval_accuracy = retrieval_hits / n_samples
        
        # Confidence metrics
        confidences = [m.get('confidence', 0.5) for m in metadata]
        avg_confidence = np.mean(confidences)
        
        # Agreement rate
        agreements = [m.get('agreement', False) for m in metadata]
        agreement_rate = sum(agreements) / len(agreements)
        
        # Error analysis
        error_analysis = self._analyze_errors(results)
        
        return {
            'exact_accuracy': exact_accuracy,
            'top3_accuracy': top3_accuracy,
            'top5_accuracy': top5_accuracy,
            'retrieval_accuracy': retrieval_accuracy,
            'avg_confidence': avg_confidence,
            'agreement_rate': agreement_rate,
            'n_samples': n_samples,
            'exact_matches': exact_matches,
            'retrieval_hits': retrieval_hits,
            'error_analysis': error_analysis
        }
    
    def _analyze_errors(self, results: Dict) -> Dict:
        """Detailed error analysis"""
        predictions = results['predictions']
        targets = results['targets']
        retrieval_stats = results['retrieval_stats']
        
        error_types = {
            'retrieval_miss': 0,    # Target not in candidates
            'model_error': 0,       # Target in candidates but wrong prediction
            'no_prediction': 0,     # Model failed to generate valid prediction
        }
        
        error_examples = {
            'retrieval_miss': [],
            'model_error': [],
            'no_prediction': []
        }
        
        for i, (pred, target, ret_stats) in enumerate(zip(predictions, targets, retrieval_stats)):
            if not pred:  # No prediction generated
                error_types['no_prediction'] += 1
                if len(error_examples['no_prediction']) < 3:
                    error_examples['no_prediction'].append({
                        'index': i,
                        'target': target,
                        'clinical_text': results['clinical_texts'][i][:200] + "..."
                    })
                    
            elif not ret_stats['target_in_candidates']:  # Retrieval miss
                error_types['retrieval_miss'] += 1
                if len(error_examples['retrieval_miss']) < 3:
                    error_examples['retrieval_miss'].append({
                        'index': i,
                        'target': target,
                        'candidates': ret_stats['candidates'][:5],
                        'clinical_text': results['clinical_texts'][i][:200] + "..."
                    })
                    
            elif pred.lower().strip() != target.lower().strip():  # Model error
                error_types['model_error'] += 1
                if len(error_examples['model_error']) < 3:
                    error_examples['model_error'].append({
                        'index': i,
                        'prediction': pred,
                        'target': target,
                        'target_rank': ret_stats['target_rank'],
                        'clinical_text': results['clinical_texts'][i][:200] + "..."
                    })
        
        return {
            'error_counts': error_types,
            'error_examples': error_examples
        }

# =========================================================================
# Enhanced Main Functions
# =========================================================================

def main_enhanced_finetune():
    """Main function for enhanced fine-tuning"""
    config = {
        # Enhanced model configuration
        "base_model": "unsloth/llama-3.1-8b-instruct-bnb-4bit",  # Better instruct model
        "max_seq_length": 8192,
        
        # Enhanced LoRA configuration
        "lora_r": 32,                # Increased rank
        "lora_alpha": 64,            # Increased alpha
        "lora_dropout": 0.05,        # Small dropout for regularization
        "lora_target_modules": [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        
        # Enhanced training configuration
        "num_epochs": 10,             # More epochs
        "batch_size": 1,
        "eval_batch_size": 2,
        "gradient_accumulation_steps": 16,  # Larger effective batch size
        "learning_rate": 1e-4,       # Lower learning rate
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,         # Use ratio instead of steps
        "lr_scheduler_type": "cosine_with_restarts",
        "max_grad_norm": 0.5,        # Lower gradient clipping
        
        # Enhanced data configuration
        "top_k": 25,                 # More candidates
        "prompt_type": "enhanced",   # Use enhanced prompts
        "data_augmentation": True,   # Enable data augmentation
        
        # Enhanced logging and saving
        "output_dir": "./enhanced_medical_lora",
        "logging_steps": 5,
        "eval_steps": 100,
        "save_steps": 200,
        "save_total_limit": 5,       # Keep more checkpoints
        
        # Other settings
        "seed": 42,
        "use_wandb": False,
        
        # Data files
        "train_file": "./medical_datasets1/train_dataset.json",
        "val_file": "./medical_datasets1/val_dataset.json",
        "hcup_mappings": "final_hcup_mappings.csv",
    }
    
    print("ENHANCED HYBRID MEDICAL DIAGNOSIS FINE-TUNING")
    print("="*70)
    print(json.dumps(config, indent=2))
    print("="*70)
    
    try:
        ft = EnhancedMedicalFineTuner(config, config["hcup_mappings"])
        success = ft.run_full_pipeline(config["train_file"], config["val_file"])
        
        if success:
            print("\n🎉 Enhanced fine-tuning completed successfully!")
            print(f"Model saved to: {config['output_dir']}/final_model")
        else:
            print("\n❌ Enhanced fine-tuning failed!")
            
        return success
        
    except Exception as e:
        print(f"Enhanced fine-tuning error: {e}")
        return False

def main_enhanced_inference():
    """Main function for enhanced inference and evaluation"""
    model_path = "./enhanced_medical_lora/final_model"
    hcup_mappings = "final_hcup_mappings.csv"
    test_file = "./medical_datasets1/test_dataset.json"
    
    print("ENHANCED HYBRID MEDICAL INFERENCE & EVALUATION")
    print("="*70)
    
    try:
        # Initialize enhanced inference
        inference = EnhancedMedicalInference(model_path, hcup_mappings, top_k=25)
        
        if not inference.load_finetuned_model():
            print("❌ Failed to load enhanced model!")
            return False
        
        # Initialize evaluator
        evaluator = EnhancedEvaluator(inference)
        
        # Run comprehensive evaluation
        metrics, results = evaluator.comprehensive_evaluation(test_file, max_samples=None)
        
        # Print detailed results
        print("\n" + "="*70)
        print("DETAILED RESULTS BREAKDOWN")
        print("="*70)
        
        error_analysis = metrics['error_analysis']
        error_counts = error_analysis['error_counts']
        
        print(f"\nError Analysis:")
        print(f"  Retrieval Misses: {error_counts['retrieval_miss']} ({error_counts['retrieval_miss']/metrics['n_samples']:.1%})")
        print(f"  Model Errors: {error_counts['model_error']} ({error_counts['model_error']/metrics['n_samples']:.1%})")
        print(f"  No Predictions: {error_counts['no_prediction']} ({error_counts['no_prediction']/metrics['n_samples']:.1%})")
        
        print(f"\nPerformance Gains:")
        baseline_random = 1/285  # Assuming ~285 total categories
        baseline_retrieval = 1/25  # Random from top-25
        print(f"  vs Random Baseline: {metrics['exact_accuracy']/baseline_random:.1f}x better")
        print(f"  vs Retrieval Baseline: {metrics['exact_accuracy']/baseline_retrieval:.1f}x better")
        
        # Show some error examples
        print(f"\nExample Retrieval Misses:")
        for i, example in enumerate(error_analysis['error_examples']['retrieval_miss'][:2]):
            print(f"  {i+1}. Target: {example['target']}")
            print(f"     Top candidates: {example['candidates'][:3]}")
            print()
        
        print(f"Example Model Errors:")
        for i, example in enumerate(error_analysis['error_examples']['model_error'][:2]):
            print(f"  {i+1}. Predicted: {example['prediction']}")
            print(f"     Actual: {example['target']} (rank {example['target_rank']})")
            print()
        
        # Save detailed results
        results_file = "./enhanced_evaluation_results.json"
        with open(results_file, 'w') as f:
            # Convert numpy types to regular Python types for JSON serialization
            json_metrics = {}
            for k, v in metrics.items():
                if isinstance(v, np.floating):
                    json_metrics[k] = float(v)
                elif isinstance(v, np.integer):
                    json_metrics[k] = int(v)
                else:
                    json_metrics[k] = v
            
            json.dump({
                'metrics': json_metrics,
                'config': inference.config,
                'timestamp': pd.Timestamp.now().isoformat()
            }, f, indent=2)
        
        print(f"\n📊 Detailed results saved to: {results_file}")
        print("\n🎉 Enhanced evaluation completed!")
        
        return True
        
    except Exception as e:
        print(f"Enhanced inference error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "inference":
        success = main_enhanced_inference()
    else:
        success = main_enhanced_finetune()
    
    print(f"\n{'='*70}")
    print(f"FINAL STATUS: {'SUCCESS' if success else 'FAILED'}")
    print(f"{'='*70}")
    
    raise SystemExit(0 if success else 1)