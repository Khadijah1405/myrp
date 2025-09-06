#!/usr/bin/env python3
"""
Hybrid Medical Diagnosis System: Retrieval + Unsloth LoRA (single-GPU)
- BERT retriever -> multiple-choice prompt -> LoRA SFT
- Safe single-GPU config (no DDP), correct HF args, lean LoRA targets
"""

# ---- GPU pin MUST happen before torch/unsloth imports ----
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # change to the GPU id you want

import json
import re
from datetime import datetime
from typing import List, Dict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import TrainingArguments, Trainer
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from unsloth import FastLanguageModel, is_bfloat16_supported
    UNSLOTH_OK = True
except Exception as e:
    print("Unsloth not installed:", e)
    UNSLOTH_OK = False

# ========================================================================================
# Candidate Retrieval
# ========================================================================================

class MedicalCandidateRetriever:
    def __init__(self, hcup_mappings_csv: str):
        print("Loading official CCS categories...")
        self.official_categories = self._load_ccs_categories(hcup_mappings_csv)
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2")

        print("Computing CCS category embeddings...")
        self.category_embeddings = self.encoder.encode(
            self.official_categories,
            show_progress_bar=True,
            normalize_embeddings=True
        )
        print(f"Ready with {len(self.official_categories)} CCS categories")

    def _load_ccs_categories(self, hcup_csv_path: str) -> List[str]:
        df = pd.read_csv(hcup_csv_path)
        categories = []
        for _, row in df.iterrows():
            category = row.get('category_description', '')
            if pd.notna(category) and str(category).strip():
                categories.append(str(category).strip())
        return list(sorted(set(categories)))

    def get_candidates(self, clinical_text: str, top_k: int = 20) -> List[str]:
        if not clinical_text:
            return self.official_categories[:top_k]
        clean_text = clinical_text.replace("**", "").replace("|", " ")
        clean_text = " ".join(clean_text.split())
        text_emb = self.encoder.encode([clean_text], normalize_embeddings=True)
        sims = cosine_similarity(text_emb, self.category_embeddings).flatten()
        top_idx = np.argsort(sims)[::-1][:top_k]
        return [self.official_categories[i] for i in top_idx]

# ========================================================================================
# Dataset
# ========================================================================================

class HybridMedicalDataset(Dataset):
    def __init__(self, data_items: List[Dict], tokenizer, retriever, max_length: int = 2048):
        self.data_items = data_items
        self.tokenizer = tokenizer
        self.retriever = retriever
        self.max_length = max_length

    def __len__(self):
        return len(self.data_items)

    def _mc_prompt(self, clinical_text: str, target: str) -> str:
        candidates = self.retriever.get_candidates(clinical_text, top_k=20)
        if target not in candidates:
            candidates = candidates[:-1] + [target] if len(candidates) >= 1 else [target]

        import random
        random.seed(42)
        shuffled = candidates.copy()
        random.shuffle(shuffled)
        correct_idx = shuffled.index(target) + 1

        prompt = (
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            "You are a medical expert. Select the most appropriate diagnosis from the options."
            "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
            "Medical case analysis. Select the most appropriate diagnosis.\n\n"
            f"CLINICAL CASE:\n{clinical_text}\n\nDIAGNOSIS OPTIONS:"
        )
        for i, cat in enumerate(shuffled, 1):
            prompt += f"\n{i:2d}. {cat}"
        prompt += (
            f"\n\nAnalyze the clinical findings and select the number (1-{len(shuffled)}) "
            f"that best matches:\nAnswer: {correct_idx}<|eot_id|>"
        )
        return prompt

    def __getitem__(self, idx):
        item = self.data_items[idx]
        text = self._mc_prompt(item['clinical_text'], item['target'])

        enc = self.tokenizer(
            text, truncation=True, max_length=self.max_length,
            padding="max_length", return_tensors="pt"
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": enc["input_ids"].squeeze(0),
        }

# ========================================================================================
# Fine-tuner
# ========================================================================================

class HybridMedicalFineTuner:
    def __init__(self, config: Dict, hcup_mappings_csv: str):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.retriever = MedicalCandidateRetriever(hcup_mappings_csv)
        print("Hybrid Medical Fine-tuner initialized | device:", self.device)

    def load_base_model(self):
        if not UNSLOTH_OK:
            print("Error: Unsloth required")
            return False

        print("Loading base model with LoRA (single GPU)...")
        try:
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=self.config.get("base_model", "unsloth/llama-3-8b-bnb-4bit"),
                max_seq_length=self.config.get("max_seq_length", 2048),
                dtype=None,
                load_in_4bit=True,
                device_map={"": 0},  # single GPU
            )

            # Lean LoRA targets (no embeddings/lm_head)
            self.model = FastLanguageModel.get_peft_model(
                self.model,
                r=self.config.get("lora_r", 16),
                target_modules=self.config.get("lora_target_modules", [
                    "q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"
                ]),
                lora_alpha=self.config.get("lora_alpha", 32),
                lora_dropout=self.config.get("lora_dropout", 0.0),  # 0.0 = fastest in Unsloth
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=42,
                use_rslora=False,
                loftq_config=None,
            )

            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            self.tokenizer.padding_side = "right"

            trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            print(f"Model ready | trainable params: {trainable:,}")
            return True
        except Exception as e:
            print("Model loading failed:", e)
            return False

    def load_datasets(self, train_file: str, val_file: str):
        print("Loading datasets...")
        try:
            with open(train_file, "r") as f:
                train_data = json.load(f)
            with open(val_file, "r") as f:
                val_data = json.load(f)

            print(f"Train samples: {len(train_data)} | Val samples: {len(val_data)}")
            max_len = self.config.get("max_seq_length", 2048)
            train_ds = HybridMedicalDataset(train_data, self.tokenizer, self.retriever, max_len)
            val_ds   = HybridMedicalDataset(val_data,   self.tokenizer, self.retriever, max_len)
            return train_ds, val_ds
        except Exception as e:
            print("Dataset loading failed:", e)
            return None, None

    def fine_tune(self, train_dataset, val_dataset):
        print("Starting hybrid fine-tuning (single GPU)...")

        # in case TRL_OK is not global
        global TRL_OK
        if "TRL_OK" not in globals():
            TRL_OK = False

        # ---- build TrainingArguments with compatibility shim ----
        from inspect import signature
        # common args
        ta_kwargs = dict(
            output_dir=self.config.get('output_dir', './hybrid_medical_lora'),
            num_train_epochs=self.config.get('num_epochs', 4),
            per_device_train_batch_size=self.config.get('batch_size', 4),
            per_device_eval_batch_size=self.config.get('eval_batch_size', 8),
            gradient_accumulation_steps=self.config.get('gradient_accumulation_steps', 4),
            learning_rate=self.config.get('learning_rate', 1e-4),
            weight_decay=self.config.get('weight_decay', 0.01),
            logging_steps=self.config.get('logging_steps', 10),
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
            lr_scheduler_type=self.config.get('lr_scheduler_type', "cosine"),
            max_grad_norm=self.config.get('max_grad_norm', 1.0),
            seed=self.config.get('seed', 42),
            report_to=(["wandb"] if self.config.get('use_wandb', False) else []),
            save_safetensors=True,
        )

        # pick the right key based on your local transformers build
        if "evaluation_strategy" in signature(TrainingArguments).parameters:
            ta_kwargs["evaluation_strategy"] = "steps"
        else:
            ta_kwargs["eval_strategy"] = "steps"

        # make sure we don't accidentally trigger DDP knobs on single GPU
        # (leaving these unset avoids "Default process group not initialized" errors)
        args = TrainingArguments(**ta_kwargs)

        # ---- choose trainer (TRL SFTTrainer if available, else HF Trainer) ----
        if TRL_OK:
            trainer = SFTTrainer(
                model=self.model,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
                tokenizer=self.tokenizer,
                args=args,
                packing=False,
                max_seq_length=self.config.get('max_seq_length', 2048),
            )
        else:
            trainer = Trainer(
                model=self.model,
                args=args,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
                tokenizer=self.tokenizer,
            )

        # ---- actual training ----
        try:
            train_result = trainer.train()
            print(f"Training finished. Final train_loss: {float(train_result.training_loss):.4f}")
        except Exception as e:
            print(f"Training failed: {e}")
            return None

        # ---- save final model/tokenizer ----
        final_output_dir = os.path.join(self.config.get('output_dir', './hybrid_medical_lora'), 'final_model')
        os.makedirs(final_output_dir, exist_ok=True)
        trainer.save_model(final_output_dir)
        self.tokenizer.save_pretrained(final_output_dir)
        print(f"Hybrid fine-tuning completed. Model saved to: {final_output_dir}")

        # optional: basic eval summary
        try:
            metrics = trainer.evaluate()
            print(f"Eval metrics: {metrics}")
        except Exception as e:
            print(f"Evaluation failed (skipping): {e}")

        return trainer

    def run_full_pipeline(self, train_file: str, val_file: str):
        print("HYBRID MEDICAL DIAGNOSIS FINE-TUNING (single GPU)")
        print("=" * 60)
        if not self.load_base_model():
            return False
        train_ds, val_ds = self.load_datasets(train_file, val_file)
        if train_ds is None:
            return False
        tr = self.fine_tune(train_ds, val_ds)
        return tr is not None

# ========================================================================================
# Inference
# ========================================================================================

class HybridMedicalInference:
    def __init__(self, model_path: str, hcup_mappings_csv: str):
        self.model_path = model_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.retriever = MedicalCandidateRetriever(hcup_mappings_csv)
        self.model = None
        self.tokenizer = None

    def load_finetuned_model(self):
        if not UNSLOTH_OK:
            return False
        print("Loading fine-tuned model from:", self.model_path)
        try:
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=self.model_path,
                max_seq_length=2048,
                dtype=None,
                load_in_4bit=True,
                device_map={"": 0},
            )
            FastLanguageModel.for_inference(self.model)
            self.model.eval()
            torch.set_grad_enabled(False)
            return True
        except Exception as e:
            print("Failed to load fine-tuned model:", e)
            return False

    def predict(self, clinical_text: str) -> str:
        if not self.model:
            return ""
        candidates = self.retriever.get_candidates(clinical_text, top_k=20)
        prompt = "Medical case analysis. Select the most appropriate diagnosis.\n\n"
        prompt += f"CLINICAL CASE:\n{clinical_text}\n\nDIAGNOSIS OPTIONS:"
        for i, c in enumerate(candidates, 1):
            prompt += f"\n{i:2d}. {c}"
        prompt += f"\n\nSelect the number (1-{len(candidates)}):\nAnswer:"

        try:
            inp = self.tokenizer(prompt, return_tensors="pt", max_length=1800, truncation=True)
            inp = {k: v.to("cuda") for k, v in inp.items()}
            with torch.no_grad():
                out = self.model.generate(**inp, max_new_tokens=5, temperature=0.1, do_sample=True,
                                          pad_token_id=self.tokenizer.pad_token_id)
            resp = self.tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            nums = re.findall(r"\b(\d+)\b", resp)
            for s in nums:
                n = int(s)
                if 1 <= n <= len(candidates):
                    return candidates[n-1]
            return ""
        except Exception as e:
            print("Prediction error:", e)
            return ""

# ========================================================================================
# Main
# ========================================================================================

def main_hybrid_finetune():
    config = {
        "base_model": "unsloth/llama-3-8b-bnb-4bit",
        "max_seq_length": 2048,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "lora_target_modules": ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        "num_epochs": 3,
        "batch_size": 4,
        "eval_batch_size": 8,
        "gradient_accumulation_steps": 4,
        "learning_rate": 2e-4,
        "weight_decay": 0.01,
        "warmup_steps": 100,
        "output_dir": "./hybrid_medical_lora",
        "logging_steps": 10,
        "eval_steps": 200,
        "save_steps": 400,
        "save_total_limit": 3,
        "train_file": "./medical_datasets/train_dataset.json",
        "val_file": "./medical_datasets/val_dataset.json",
        "hcup_mappings": "final_hcup_mappings.csv",
    }
    print("HYBRID MEDICAL DIAGNOSIS FINE-TUNING (single GPU)\nConfig:", json.dumps(config, indent=2))
    try:
        ft = HybridMedicalFineTuner(config, config["hcup_mappings"])
        ok = ft.run_full_pipeline(config["train_file"], config["val_file"])
        return ok
    except Exception as e:
        print("Fine-tuning failed:", e)
        return False

def main_hybrid_inference():
    model_path = "./hybrid_medical_lora/final_model"
    hcup_mappings = "final_hcup_mappings.csv"
    test_file = "./medical_datasets/val_dataset.json"
    print("HYBRID INFERENCE TEST")
    try:
        inf = HybridMedicalInference(model_path, hcup_mappings)
        if not inf.load_finetuned_model():
            return False
        with open(test_file, "r") as f:
            data = json.load(f)
        exact = 0
        for i, item in enumerate(data[:1000], 1):
            pred = inf.predict(item["clinical_text"])
            target = item["target"]
            m = (pred.strip().lower() == target.strip().lower())
            exact += int(m)
            print(("✓" if m else "✗"), f"Sample {i}: {pred}")
        print(f"\nExact@1 on 1000: {exact}/1000 ({exact/1000:.1%})")
        return True
    except Exception as e:
        print("Inference failed:", e)
        return False

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "inference":
        ok = main_hybrid_inference()
    else:
        ok = main_hybrid_finetune()
    raise SystemExit(0 if ok else 1)