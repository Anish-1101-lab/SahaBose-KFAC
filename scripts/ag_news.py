"""
Comparative fine-tuning of Gemma-2-9b on AG News (sh0416/ag_news) using LoRA.
Compares: AdamW, SGD, Vanilla KFAC, SAHABOSE-KFAC, EKFAC, and Shampoo.
Metrics: Accuracy, Eval Loss, Train Loss.
Diagnostics (for KFAC/Sahabose): Max LogDet, Mean Condition Number, Mean Condensation (k*), Mean Effective Rank.
"""

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

# --- local ---
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from sahabose_kfac import SahaboseKFAC
from utils import extract_loss_history, load_config, plot_loss_histories

class AdapterCheckpointCallback(TrainerCallback):
    """Saves LoRA adapter weights at the midpoint and end of training."""

    def __init__(self, model, output_dir: str):
        self.model = model
        self.output_dir = output_dir
        self._total_steps = None
        self._mid_saved = False

    def on_train_begin(self, args, state, control, **kwargs):
        self._total_steps = state.max_steps
        print(
            f"\n[Checkpoint] Training for {self._total_steps} steps. "
            f"Mid-checkpoint at step {self._total_steps // 2}."
        )
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if self._mid_saved or self._total_steps is None:
            return control
        if state.global_step >= self._total_steps // 2:
            save_path = os.path.join(self.output_dir, "checkpoint_mid")
            self.model.save_pretrained(save_path)
            print(
                f"\n[Checkpoint] Mid-training adapter saved "
                f"(step {state.global_step}/{self._total_steps}) -> {save_path}"
            )
            self._mid_saved = True
        return control

    def on_train_end(self, args, state, control, **kwargs):
        save_path = os.path.join(self.output_dir, "checkpoint_final")
        self.model.save_pretrained(save_path)
        print(
            f"\n[Checkpoint] Final adapter saved "
            f"(step {state.global_step}) -> {save_path}"
        )
        return control


class MetricsCallback(TrainerCallback):
    def __init__(self, tokenizer, label_token_ids):
        self.tokenizer = tokenizer
        self.label_token_ids = label_token_ids  # dict mapping label_index to token_id
        self.accuracies = []
        self.peak_memory = 0.0

    def on_step_end(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            mem = torch.cuda.max_memory_allocated() / (1024**2)
            if mem > self.peak_memory:
                self.peak_memory = mem

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        pass


class StreamingLogCallback(TrainerCallback):
    """Appends each log event to a JSONL file immediately — one line per step."""

    def __init__(self, path: str):
        self.path = path

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return control
        with open(self.path, "a") as f:
            f.write(json.dumps({"step": state.global_step, **logs}) + "\n")
        return control


def format_ag_news_for_clm(examples, tokenizer, max_length: int = 128):
    # Labels: 1: World, 2: Sports, 3: Business, 4: Sci/Tech
    label_names = ["World", "Sports", "Business", "Sci/Tech"]
    texts = []
    for title, desc, label in zip(
        examples["title"], examples["description"], examples["label"]
    ):
        # label is 1-4, map to 0-3
        idx = label - 1
        label_name = label_names[idx]
        text = f"Title: {title}\nDescription: {desc}\nCategory: {label_name}"
        texts.append(text)

    tokenized = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
    return tokenized


def get_label_token_ids(tokenizer, label_words):
    """
    Encode label words in-context (preceded by 'Category: ') so that BPE
    tokenization matches what actually appears in the sequence.
    Falls back to direct encoding if boundary merging occurs.
    """
    prefix = "Category: "
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    prefix_len = len(prefix_ids)

    label_token_ids = []
    for word in label_words:
        full_ids = tokenizer.encode(prefix + word, add_special_tokens=False)

        if prefix_len < len(full_ids):
            # Normal case: label token(s) follow the prefix
            label_token_ids.append(full_ids[prefix_len])
        else:
            # BPE merged across the boundary — fall back to encoding word alone
            # and take the last token (handles leading-space merge edge case)
            fallback_ids = tokenizer.encode(word, add_special_tokens=False)
            label_token_ids.append(fallback_ids[-1])
            print(
                f"[WARN] BPE boundary merge for '{word}', using fallback token: {fallback_ids[-1]}"
            )

    print(f"[INFO] Label token IDs: {list(zip(label_words, label_token_ids))}")
    return label_token_ids


def compute_accuracy(model, eval_dataloader, tokenizer, device, label_words):
    model.eval()
    correct = 0
    total = 0

    # Get in-context token IDs for label words (fixes BPE leading-space mismatch)
    label_token_ids = get_label_token_ids(tokenizer, label_words)

    with torch.no_grad():
        for batch in eval_dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits  # (batch, seq_len, vocab_size)

            for i in range(input_ids.shape[0]):
                mask = labels[i] != -100
                if not mask.any():
                    continue

                valid_indices = torch.where(mask)[0]

                # Scan valid label positions for the first token that matches
                # one of our label token IDs. This is robust to multi-token
                # labels like "Sci/Tech" where last_idx would point to "Tech".
                for idx in valid_indices:
                    idx = idx.item()
                    tok = labels[i, idx].item()

                    if tok in label_token_ids:
                        # Autoregressive: position idx-1 predicts token at idx
                        pred_logits = logits[i, idx - 1, :]

                        # Only compare logits over the 4 possible label tokens
                        relevant_logits = pred_logits[label_token_ids]
                        pred_label_idx = torch.argmax(relevant_logits).item()
                        target_label_idx = label_token_ids.index(tok)

                        if pred_label_idx == target_label_idx:
                            correct += 1
                        total += 1
                        break  # only count the first label token match per sample

    accuracy = correct / total if total > 0 else 0.0
    return accuracy


def get_optimizer(opt_name, model, args):
    # All second-order optimizers inherit args.learning_rate as their base LR.
    # Returning None tells HuggingFace Trainer to use its own built-in optimizer
    # (adamw_torch for AdamW, sgd for SGD) controlled via TrainingArguments.
    if opt_name.lower() == "adamw":
        return None
    elif opt_name.lower() == "sgd":
        return None
    elif opt_name.lower() == "shampoo":
        from optims.shampoo import Shampoo
        cfg = getattr(args, "shampoo", {})
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        return Shampoo(
            trainable_params,
            lr=args.learning_rate,
            momentum=cfg.get("momentum", 0.9),
            update_freq=cfg.get("update_freq", 50),
            max_full_factor_dim=cfg.get("max_full_factor_dim", 1024),
            enable_diagnostics=cfg.get("enable_diagnostics", True),
            diagnostics_interval=cfg.get("diagnostics_interval", 1),
        )
    elif opt_name.lower() == "ekfac":
        from optims.ekfac import EKFAC
        cfg = getattr(args, "ekfac", {})
        return EKFAC(
            model,
            lr=args.learning_rate,
            momentum=cfg.get("momentum", 0.9),
            update_freq=cfg.get("update_freq", 50),
            epsilon=cfg.get("epsilon", 1e-4),
            max_full_factor_dim=cfg.get("max_full_factor_dim", 1024),
            trainable_only=cfg.get("trainable_only", True),
            enable_diagnostics=cfg.get("enable_diagnostics", True),
            diagnostics_interval=cfg.get("diagnostics_interval", 1),
        )
    elif opt_name.lower() in ["vanilla", "vanilla_kfac"]:
        cfg = getattr(args, "vanilla", {})
        return SahaboseKFAC(
            model,
            lr=args.learning_rate,
            update_freq=cfg.get("update_freq", 10),
            damping=cfg.get("damping", 1e-4),
            momentum=cfg.get("momentum", 0.9),
            weight_decay=cfg.get("weight_decay", 0.0),
            enable_diagnostics=cfg.get("enable_diagnostics", True),
            diagnostics_interval=cfg.get("diagnostics_interval", 10),
            diagnostics_print=cfg.get("diagnostics_print", False),
            enable_bose=False,
            warmup_steps=cfg.get("warmup_steps", 0),
            trainable_only=cfg.get("trainable_only", True),
        )
    elif opt_name.lower() in ["sahabose", "sahabose_kfac"]:
        cfg = getattr(args, "sahabose", {})
        return SahaboseKFAC(
            model,
            lr=args.learning_rate,
            update_freq=cfg.get("update_freq", 10),
            damping=cfg.get("damping", 1e-4),
            lp_tail=cfg.get("lp_tail", 10.0),
            mass_target=cfg.get("mass_target", 0.7),
            momentum=cfg.get("momentum", 0.9),
            weight_decay=cfg.get("weight_decay", 0.0),
            enable_diagnostics=cfg.get("enable_diagnostics", True),
            diagnostics_interval=cfg.get("diagnostics_interval", 10),
            diagnostics_print=cfg.get("diagnostics_print", False),
            enable_bose=True,
            alpha_min=cfg.get("alpha_min", 0.3),
            alpha_max=cfg.get("alpha_max", 1.0),
            warmup_steps=cfg.get("warmup_steps", 1000),
            trainable_only=cfg.get("trainable_only", True),
        )
    return None


def aggregate_diagnostics(opt):
    """
    Aggregate diagnostics from optimizer history.
    SAHABOSE stores entries with a factor_type field (_annealed preferred over _raw).
    EKFAC and Shampoo store plain entries with no factor_type; all entries are used.
    """
    diagnostics = {
        "max_logdet": 0.0,
        "mean_kappa": 0.0,
        "mean_kstar": 0.0,
        "mean_reff": 0.0,
    }

    if opt is None or not hasattr(opt, "diagnostics_history"):
        return diagnostics

    history = opt.diagnostics_history
    if not history:
        return diagnostics

    # SAHABOSE entries carry a factor_type key; EKFAC/Shampoo entries do not.
    if "factor_type" in history[0]:
        factors = [d for d in history if "_annealed" in (d.get("factor_type") or "")]
        if not factors:
            factors = [d for d in history if "_raw" in (d.get("factor_type") or "")]
    else:
        factors = history

    if not factors:
        return diagnostics

    diagnostics["max_logdet"] = max(d["log_det"] for d in factors)
    diagnostics["mean_kappa"] = sum(d["kappa"] for d in factors) / len(factors)
    diagnostics["mean_kstar"] = sum(d["k_star"] for d in factors) / len(factors)
    diagnostics["mean_reff"] = sum(d["reff"] for d in factors) / len(factors)

    return diagnostics


def run_training_for_optimizer(
    opt_name,
    model,
    args,
    tokenized_train,
    tokenized_eval,
    tokenizer,
    data_collator,
    device,
    bf16,
):
    print(f"\n{'=' * 60}")
    print(f"RUNNING OPTIMIZER: {opt_name}")
    print(f"{'=' * 60}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    opt = get_optimizer(opt_name, model, args)

    opt_out_dir = os.path.join(args.output_dir, opt_name.replace(" ", "_").lower())
    training_args = TrainingArguments(
        output_dir=opt_out_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        logging_steps=10,
        eval_strategy="no",  # Manual eval for accuracy
        save_strategy="no",
        report_to="wandb" if getattr(args, "use_wandb", False) else "none",
        run_name=f"ag_news_{opt_name}",
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        max_grad_norm=args.max_grad_norm,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_epsilon=1e-8,
        use_cpu=(device.type == "cpu"),
        bf16=False,
        fp16=False,
    )

    if opt_name.lower() == "adamw":
        training_args.optim = "adamw_torch"
    elif opt_name.lower() == "sgd":
        training_args.optim = "sgd"

    os.makedirs(opt_out_dir, exist_ok=True)
    mem_cb = MetricsCallback(tokenizer, {})
    ckpt_cb = AdapterCheckpointCallback(model, opt_out_dir)
    log_cb = StreamingLogCallback(os.path.join(opt_out_dir, "logs.jsonl"))
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        data_collator=data_collator,
        callbacks=[mem_cb, ckpt_cb, log_cb],
        optimizers=(opt, None) if opt is not None else (None, None),
    )

    start_time = time.time()
    train_res = trainer.train()
    train_time = time.time() - start_time

    # Manual evaluation for accuracy (with fixed label token ID computation)
    eval_dataloader = trainer.get_eval_dataloader()
    label_words = ["World", "Sports", "Business", "Sci/Tech"]
    accuracy = compute_accuracy(model, eval_dataloader, tokenizer, device, label_words)

    # Eval loss via Trainer
    eval_res = trainer.evaluate()
    history = extract_loss_history(trainer.state.log_history)

    # Diagnostics (KFAC/Sahabose only)
    diagnostics = aggregate_diagnostics(opt)

    return {
        "time": train_time,
        "peak_mem": mem_cb.peak_memory,
        "train_loss": train_res.training_loss,
        "eval_loss": eval_res["eval_loss"],
        "accuracy": accuracy,
        "diagnostics": diagnostics,
        "history": history,
        "checkpoint_mid": os.path.join(opt_out_dir, "checkpoint_mid"),
        "checkpoint_final": os.path.join(opt_out_dir, "checkpoint_final"),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="AG News LoRA optimizer benchmark")
    parser.add_argument("--config", required=True, metavar="PATH",
                        help="Path to YAML config file (e.g. configs/ag_news.yaml)")
    return load_config(parser.parse_args().config)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)

    if getattr(args, "use_wandb", False):
        import wandb

        os.environ["WANDB_PROJECT"] = args.wandb_project

    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
    else:
        device = torch.device("cpu")

    bf16 = device.type == "cuda"

    # ------------------------------------------------------------------
    # Tokenizer — pad token must exist for DataCollatorForLanguageModeling
    # ------------------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ------------------------------------------------------------------
    # Dataset — AG News has 4 classes: World, Sports, Business, Sci/Tech.
    # args.dataset_size / args.eval_size cap the splits for quick runs.
    # ------------------------------------------------------------------
    print("Loading AG News (sh0416/ag_news)...")
    dataset = load_dataset("sh0416/ag_news")
    dataset_train = dataset["train"]
    dataset_eval = dataset["test"]

    if args.dataset_size is not None:
        dataset_train = dataset_train.select(
            range(min(args.dataset_size, len(dataset_train)))
        )
    if args.eval_size is not None:
        dataset_eval = dataset_eval.select(
            range(min(args.eval_size, len(dataset_eval)))
        )

    print(f"Train size: {len(dataset_train)}, Eval size: {len(dataset_eval)}")

    # Tokenize: each example is formatted as a CLM prompt ending with the label word.
    # Accuracy is computed by comparing logits over the 4 label tokens at that position.
    tokenized_train = dataset_train.map(
        lambda ex: format_ag_news_for_clm(ex, tokenizer, max_length=args.max_length),
        batched=True,
        remove_columns=dataset_train.column_names,
    )
    tokenized_eval = dataset_eval.map(
        lambda ex: format_ag_news_for_clm(ex, tokenizer, max_length=args.max_length),
        batched=True,
        remove_columns=dataset_eval.column_names,
    )

    # mlm=False: causal LM (next-token prediction), not masked LM
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # ------------------------------------------------------------------
    # LoRA model factory — called fresh for each optimizer so weights
    # are never shared between runs (fair comparison).
    # LoRA rank/alpha/dropout come from args.lora_r/lora_alpha/lora_dropout.
    # ------------------------------------------------------------------
    def get_lora_model():
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name, torch_dtype=torch.float32, attn_implementation="sdpa"
        )
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "v_proj"],
        )
        return get_peft_model(model, lora_config)

    # ------------------------------------------------------------------
    # Training loop — each optimizer runs independently on a fresh model.
    # Memory is explicitly freed between runs to avoid OOM on large models.
    # ------------------------------------------------------------------
    results = {}
    for opt_name in args.optimizers:
        model = get_lora_model()
        res = run_training_for_optimizer(
            opt_name,
            model,
            args,
            tokenized_train,
            tokenized_eval,
            tokenizer,
            data_collator,
            device,
            bf16,
        )
        results[opt_name] = res
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Final Report
    print("\n" + "=" * 110)
    print(
        f"{'Optimizer':<15} | {'Acc':<8} | {'Eval Loss':<10} | {'Train Loss':<10} | "
        f"{'Max LogDet':<10} | {'Mean Kappa':<10} | {'Mean k*':<8} | {'Mean r_eff':<10} | {'Time (s)':<10}"
    )
    print("-" * 110)
    for opt in args.optimizers:
        r = results[opt]
        d = r["diagnostics"]
        print(
            f"{opt:<15} | {r['accuracy']:<8.4f} | {r['eval_loss']:<10.4f} | {r['train_loss']:<10.4f} | "
            f"{d.get('max_logdet', 0):<10.2f} | {d.get('mean_kappa', 0):<10.2f} | "
            f"{d.get('mean_kstar', 0):<8.2f} | {d.get('mean_reff', 0):<10.2f} | "
            f"{r['time']:<10.1f}"
        )
    print("=" * 110)

    plot_path = plot_loss_histories(
        {opt: results[opt]["history"] for opt in args.optimizers},
        os.path.join(args.output_dir, "ag_news_loss_curves.png"),
        "AG News Training Dynamics",
    )
    print(f"Loss plot saved to: {plot_path}")

    print("\n--- Checkpoint Paths ---")
    for opt in args.optimizers:
        r = results[opt]
        print(
            f"  {opt:<15}  mid -> {r['checkpoint_mid']}"
            f"\n  {'':15}  end -> {r['checkpoint_final']}"
        )


if __name__ == "__main__":
    main()
