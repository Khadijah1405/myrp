#!/usr/bin/env python3
"""
Hybrid Medical Diagnosis: Retriever + Unsloth LoRA (single GPU, 8k ctx)
- TRL SFTTrainer (preferred) with 🤗 Datasets; fallback to HF Trainer.
- GPU pinned via CUDA_VISIBLE_DEVICES (defaults to physical GPU 1).
"""

# ============================ EARLY ENV SETUP ============================
import os
os.environ["CUDA_VISIBLE_DEVICES"] = os.getenv("GPU_ID", "1")  # default to GPU 1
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
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.metrics.pairwise import cosine_similarity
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


# =========================================================================
# Candidate Retrieval
# =========================================================================

class MedicalCandidateRetriever:
    def __init__(self, hcup_mappings_csv: str, device: str = None):
        print("Loading official CCS categories...")
        self.official_categories = self._load_ccs_categories(hcup_mappings_csv)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        print("Loading SentenceTransformer encoder on", self.device)
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2", device=self.device)
        self.encoder.max_seq_length = 512

        print("Computing CCS category embeddings...")
        self.category_embeddings = self.encoder.encode(
            self.official_categories,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        print(f"Ready with {len(self.official_categories)} CCS categories")

    def _load_ccs_categories(self, hcup_csv_path: str) -> List[str]:
        df = pd.read_csv(hcup_csv_path)
        cats = []
        for _, row in df.iterrows():
            c = row.get('category_description', '')
            if pd.notna(c) and str(c).strip():
                cats.append(str(c).strip())
        return sorted(set(cats))

    def get_candidates(self, clinical_text: str, top_k: int = 25) -> List[str]:
        if not clinical_text:
            return self.official_categories[:top_k]
        clean_text = clinical_text.replace("**", "").replace("|", " ")
        clean_text = " ".join(clean_text.split())
        text_emb = self.encoder.encode([clean_text], normalize_embeddings=True, convert_to_numpy=True)
        sims = cosine_similarity(text_emb, self.category_embeddings).flatten()
        top_idx = np.argsort(sims)[::-1][:top_k]
        return [self.official_categories[i] for i in top_idx]


# =========================================================================
# Prompt building
# =========================================================================

LLAMA_SYS = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
LLAMA_USR = "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
LLAMA_ASN = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
LLAMA_EOT = "<|eot_id|>"

def build_mc_prompt(clinical_text: str, options: List[str], answer_idx_1based: int) -> str:
    """Multiple-choice chat; answer lives in assistant turn (just the number)."""
    sys = "You are a medical expert. Select the most appropriate diagnosis from the options."
    user = (
        "Medical case analysis. Select the most appropriate diagnosis.\n\n"
        f"CLINICAL CASE:\n{clinical_text}\n\nDIAGNOSIS OPTIONS:"
    )
    for i, cat in enumerate(options, 1):
        user += f"\n{i:2d}. {cat}"
    user += f"\n\nRespond with only the number (1-{len(options)})."
    assistant = str(answer_idx_1based)
    return f"{LLAMA_SYS}{sys}{LLAMA_USR}{user}{LLAMA_ASN}{assistant}{LLAMA_EOT}"

def _build_prompt_for_item(item: Dict, retriever, top_k: int = 15) -> str:
    text = item["clinical_text"]
    target = item["target"]
    candidates = retriever.get_candidates(text, top_k=top_k)
    if target not in candidates:
        candidates = (candidates[:-1] + [target]) if len(candidates) else [target]
    base_seed = int(item.get("hadm_id") or 0)
    rng = np.random.RandomState(base_seed)
    idxs = np.arange(len(candidates))
    rng.shuffle(idxs)
    shuffled = [candidates[i] for i in idxs]
    correct_idx = shuffled.index(target) + 1  # 1-based
    return build_mc_prompt(text, shuffled, correct_idx)


# =========================================================================
# PyTorch Dataset (HF Trainer fallback)
# =========================================================================

class HybridMedicalDataset(Dataset):
    def __init__(self, data_items: List[Dict], retriever: MedicalCandidateRetriever,
                 tokenizer, max_length: int = 8192, top_k: int = 15):
        self.data_items = data_items
        self.retriever = retriever
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.top_k = top_k

    def __len__(self):
        return len(self.data_items)

    def __getitem__(self, idx):
        item = self.data_items[idx]
        prompt = _build_prompt_for_item(item, self.retriever, self.top_k)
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
# Fine-tuner
# =========================================================================

class HybridMedicalFineTuner:
    def __init__(self, config: Dict, hcup_mappings_csv: str):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.retriever = MedicalCandidateRetriever(hcup_mappings_csv, device=self.device)
        self.model = None
        self.tokenizer = None
        print("Hybrid Medical Fine-tuner initialized | device:", self.device)

    def load_base_model(self) -> bool:
        if not UNSLOTH_OK:
            print("Error: Unsloth is required.")
            return False
        base = self.config.get("base_model", "unsloth/llama-3-8b-bnb-4bit")
        max_len = self.config.get("max_seq_length", 8192)
        print("Loading base model with LoRA (single GPU)...")
        try:
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=base,
                max_seq_length=max_len,
                dtype=None,
                load_in_4bit=True,
                device_map={"": 0},  # after CUDA_VISIBLE_DEVICES mask, this is the selected GPU
            )
            # tokenizer safety
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            self.tokenizer.padding_side = "right"
            self.tokenizer.model_max_length = max_len
            # LoRA
            self.model = FastLanguageModel.get_peft_model(
                self.model,
                r=self.config.get("lora_r", 16),
                target_modules=self.config.get("lora_target_modules", [
                    "q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"
                ]),
                lora_alpha=self.config.get("lora_alpha", 32),
                lora_dropout=self.config.get("lora_dropout", 0.0),
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=self.config.get("seed", 42),
                use_rslora=False,
                loftq_config=None,
            )
            trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            print(f"Model ready | trainable params: {trainable:,}")
            return True
        except Exception as e:
            print("Model loading failed:", e)
            return False

    def load_datasets(self, train_file: str, val_file: str):
        print("Loading datasets...")
        try:
            with open(train_file, "r", encoding="utf-8") as f:
                train_data = json.load(f)
            with open(val_file, "r", encoding="utf-8") as f:
                val_data = json.load(f)
            print(f"Train samples: {len(train_data)} | Val samples: {len(val_data)}")

            max_len = self.config.get("max_seq_length", 8192)
            top_k  = self.config.get("top_k", 15)

            if TRL_OK and HFDS_OK:
                train_prompts = [{"text": _build_prompt_for_item(it, self.retriever, top_k)} for it in train_data]
                val_prompts   = [{"text": _build_prompt_for_item(it, self.retriever, top_k)} for it in val_data]
                train_ds = HFDataset.from_list(train_prompts)
                val_ds   = HFDataset.from_list(val_prompts)
            else:
                train_ds = HybridMedicalDataset(train_data, self.retriever,
                                                tokenizer=self.tokenizer, max_length=max_len, top_k=top_k)
                val_ds   = HybridMedicalDataset(val_data,   self.retriever,
                                                tokenizer=self.tokenizer, max_length=max_len, top_k=top_k)
            return train_ds, val_ds
        except Exception as e:
            print("Dataset loading failed:", e)
            return None, None

    def fine_tune(self, train_dataset, val_dataset):
        print("Starting hybrid fine-tuning (single GPU)...")
        out_dir = self.config.get('output_dir', './hybrid_medical_lora')
        max_len = self.config.get('max_seq_length', 8192)

        # Build TrainingArguments kwargs with HF-version compatibility
        from inspect import signature
        ta_kwargs = dict(
            output_dir=out_dir,
            num_train_epochs=self.config.get('num_epochs', 3),
            per_device_train_batch_size=self.config.get('batch_size', 1),
            per_device_eval_batch_size=self.config.get('eval_batch_size', 2),
            gradient_accumulation_steps=self.config.get('gradient_accumulation_steps', 8),
            learning_rate=self.config.get('learning_rate', 2e-4),
            weight_decay=self.config.get('weight_decay', 0.01),
            logging_steps=self.config.get('logging_steps', 10),
            eval_steps=self.config.get('eval_steps', 200),
            save_steps=self.config.get('save_steps', 400),
            save_total_limit=self.config.get('save_total_limit', 3),
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            warmup_steps=self.config.get('warmup_steps', 100),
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
        sig_params = signature(TrainingArguments).parameters
        if "evaluation_strategy" in sig_params:
            ta_kwargs["evaluation_strategy"] = "steps"
        elif "eval_strategy" in sig_params:
            ta_kwargs["eval_strategy"] = "steps"
        if "do_eval" in sig_params:
            ta_kwargs["do_eval"] = True
        args = TrainingArguments(**ta_kwargs)

        # Trainer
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

        # Train
        try:
            train_result = trainer.train()
            print(f"Training finished. Final train_loss: {float(train_result.training_loss):.4f}")
        except Exception as e:
            print(f"Training failed: {e}")
            return None

        # Save
        final_output_dir = os.path.join(out_dir, 'final_model')
        os.makedirs(final_output_dir, exist_ok=True)
        trainer.save_model(final_output_dir)
        self.tokenizer.save_pretrained(final_output_dir)
        print(f"Hybrid fine-tuning completed. Model saved to: {final_output_dir}")

        # Eval
        try:
            metrics = trainer.evaluate()
            print(f"Eval metrics: {metrics}")
        except Exception as e:
            print(f"Evaluation failed (skipping): {e}")

        return trainer

    def run_full_pipeline(self, train_file: str, val_file: str) -> bool:
        print("HYBRID MEDICAL DIAGNOSIS FINE-TUNING (single GPU)")
        print("=" * 60)
        if not self.load_base_model():
            return False
        train_ds, val_ds = self.load_datasets(train_file, val_file)
        if train_ds is None:
            return False
        tr = self.fine_tune(train_ds, val_ds)
        return tr is not None


# =========================================================================
# Inference
# =========================================================================

class HybridMedicalInference:
    def __init__(self, model_path: str, hcup_mappings_csv: str, top_k: int = 15):
        self.model_path = model_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.retriever = MedicalCandidateRetriever(hcup_mappings_csv, device=self.device)
        self.model = None
        self.tokenizer = None
        self.top_k = top_k

    def load_finetuned_model(self) -> bool:
        if not UNSLOTH_OK:
            print("Unsloth required for loading.")
            return False
        print("Loading fine-tuned model from:", self.model_path)
        try:
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=self.model_path,
                max_seq_length=8192,
                dtype=None,
                load_in_4bit=True,
                device_map={"": 0},
            )
            self.tokenizer.model_max_length = 8192
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            FastLanguageModel.for_inference(self.model)
            self.model.eval()
            torch.set_grad_enabled(False)
            return True
        except Exception as e:
            print("Failed to load fine-tuned model:", e)
            return False

    def _build_eval_prompt(self, clinical_text: str, options: List[str]) -> str:
        sys = "You are a medical expert. Select the most appropriate diagnosis from the options."
        user = (
            "Medical case analysis. Select the most appropriate diagnosis.\n\n"
            f"CLINICAL CASE:\n{clinical_text}\n\nDIAGNOSIS OPTIONS:"
        )
        for i, cat in enumerate(options, 1):
            user += f"\n{i:2d}. {cat}"
        user += f"\n\nRespond with only the number (1-{len(options)})."
        return f"{LLAMA_SYS}{sys}{LLAMA_USR}{user}{LLAMA_ASN}"

    def predict(self, clinical_text: str) -> str:
        if not self.model:
            return ""
        candidates = self.retriever.get_candidates(clinical_text, top_k=self.top_k)
        prompt = self._build_eval_prompt(clinical_text, candidates)
        try:
            inp = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=8100)
            inp = {k: v.to(self.model.device) for k, v in inp.items()}
            with torch.no_grad():
                out = self.model.generate(
                    **inp,
                    max_new_tokens=3,
                    temperature=0.0,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            resp = self.tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            m = re.search(r"\b(\d{1,3})\b", resp)
            if m:
                n = int(m.group(1))
                if 1 <= n <= len(candidates):
                    return candidates[n-1]
            return ""
        except Exception as e:
            print("Prediction error:", e)
            return ""


# =========================================================================
# Main
# =========================================================================

def main_hybrid_finetune():
    config = {
        "base_model": "unsloth/llama-3-8b-bnb-4bit",
        "max_seq_length": 8192,   # 8k context
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "lora_target_modules": ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        # training
        "num_epochs": 3,
        "batch_size": 1,                  # 8k ctx → keep small
        "eval_batch_size": 2,
        "gradient_accumulation_steps": 8, # effective batch size ≈ 8
        "learning_rate": 2e-4,
        "weight_decay": 0.01,
        "warmup_steps": 100,
        "output_dir": "./hybrid_medical_lora1",
        "logging_steps": 10,
        "eval_steps": 200,
        "save_steps": 400,
        "save_total_limit": 3,
        "lr_scheduler_type": "cosine",
        "max_grad_norm": 1.0,
        "seed": 42,
        "use_wandb": False,
        # data
        "train_file": "./medical_datasetsfull/train_dataset.json",
        "val_file": "./medical_datasetsfull/val_dataset.json",
        "hcup_mappings": "final_hcup_mappings.csv",
        "top_k": 15,
    }
    print("HYBRID MEDICAL DIAGNOSIS FINE-TUNING (single GPU)")
    print(json.dumps(config, indent=2))
    try:
        ft = HybridMedicalFineTuner(config, config["hcup_mappings"])
        ok = ft.run_full_pipeline(config["train_file"], config["val_file"])
        return ok
    except Exception as e:
        print("Fine-tuning failed:", e)
        return False


def main_hybrid_inference():
    model_path = "./hybrid_medical_lora1/final_model"
    hcup_mappings = "final_hcup_mappings.csv"
    test_file = "./medical_datasetsfull/val_dataset.json"
    print("HYBRID INFERENCE TEST")
    try:
        inf = HybridMedicalInference(model_path, hcup_mappings, top_k=25)
        if not inf.load_finetuned_model():
            return False
        with open(test_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        exact = 0
        N = min(1000, len(data))
        for i, item in enumerate(data[:N], 1):
            pred = inf.predict(item["clinical_text"])
            target = item["target"]
            ok = (pred.strip().lower() == target.strip().lower())
            exact += int(ok)
            print(("✓" if ok else "✗"), f"Sample {i}: pred={pred} | gold={target}")
        print(f"\nExact@1 on {N}: {exact}/{N} ({exact/max(1,N):.1%})")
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