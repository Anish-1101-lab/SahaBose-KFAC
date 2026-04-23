"""
Comparative fine-tuning of Gemma-2-9b on AG News (sh0416/ag_news) using LoRA.
Compares: AdamW, SGD, Vanilla KFAC, and SABER-KFAC.
Metrics: Accuracy, Eval Loss, Train Loss.
Diagnostics (for KFAC/Saber): Max LogDet, Mean Condition Number, Mean Condensation (k*), Mean Effective Rank.
"""
import subprocess
import sys
import argparse
import os
import time
import gc
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    TrainerCallback,
)

# Import SaberKFAC from the local package
from saber.optimizer import SaberKFAC


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate LoRA on AG News (Optimizers Comparison)")
    parser.add_argument("--model-name", type=str, default="google/gemma-2-9b")
    parser.add_argument("--dataset-size", type=int, default=500, help="Train size")
    parser.add_argument("--eval-size", type=int, default=1000, help="Eval size")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-6) # Safer LR for 9B
    parser.add_argument("--warmup-ratio", type=float, default=0.1) # Conservative warmup
    parser.add_argument("--max-grad-norm", type=float, default=0.5) # Strict clipping

    # LoRA config
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)

    parser.add_argument("--output-dir", type=str, default="./ag_news_lora_eval")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--optimizers", nargs="+", default=["adamw", "sgd", "vanilla", "saber"],
                        help="List of optimizers to run")
    parser.add_argument("--use-wandb", action="store_true", help="Enable W&B logging")
    parser.add_argument("--wandb-project", type=str, default="saber-kfac-ag-news")
    return parser.parse_args()


class MetricsCallback(TrainerCallback):
    def __init__(self, tokenizer, label_token_ids):
        self.tokenizer = tokenizer
        self.label_token_ids = label_token_ids  # dict mapping label_index to token_id
        self.accuracies = []
        self.peak_memory = 0.0

    def on_step_end(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            mem = torch.cuda.max_memory_allocated() / (1024 ** 2)
            if mem > self.peak_memory:
                self.peak_memory = mem

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        pass


def format_ag_news_for_clm(examples, tokenizer, max_length: int = 128):
    # Labels: 1: World, 2: Sports, 3: Business, 4: Sci/Tech
    label_names = ["World", "Sports", "Business", "Sci/Tech"]
    texts = []
    for title, desc, label in zip(examples["title"], examples["description"], examples["label"]):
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
            print(f"[WARN] BPE boundary merge for '{word}', using fallback token: {fallback_ids[-1]}")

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
    if opt_name.lower() == "adamw":
        return None
    elif opt_name.lower() == "sgd":
        return None
    elif opt_name.lower() in ["vanilla", "vanilla_kfac"]:
        # Vanilla KFAC: standard inversion, no Saha annealing, no Bose condensation
        return SaberKFAC(
            model,
            lr=args.learning_rate,
            update_freq=10,          # spec: 10 (was 50)
            damping=1e-4,            # spec: 1e-4
            lp_tail=0.01,            # spec: 1e-2
            momentum=0.9,
            weight_decay=0.0,
            enable_diagnostics=True,
            diagnostics_interval=10,
            diagnostics_print=False,
            enable_bose=False,       # No Bose for vanilla
            alpha_min=1.0,           # No annealing for vanilla (alpha always 1.0)
            alpha_max=1.0,
            warmup_steps=0,
            trainable_only=True,
        )
    elif opt_name.lower() in ["saber", "saber_kfac"]:
        # SABER-KFAC: full Saha annealing + Bose condensation pipeline
        return SaberKFAC(
            model,
            lr=args.learning_rate,
            update_freq=10,          # spec: 10 (was 50)
            damping=1e-4,            # spec: 1e-4
            lp_tail=0.01,            # spec: 1e-2 (was 1.0)
            momentum=0.9,
            weight_decay=0.0,
            enable_diagnostics=True,
            diagnostics_interval=10,
            diagnostics_print=False,
            enable_bose=True,        # Enable Bose condensation
            alpha_min=0.3,           # Saha annealing: start at 0.3
            alpha_max=1.0,           # Saha annealing: ramp to 1.0
            warmup_steps=1000,       # spec: 1000 (was 0!)
            trainable_only=True,
        )
    return None


def aggregate_diagnostics(opt):
    """
    Aggregate diagnostics from optimizer history.
    Prefers annealed factors; falls back to raw.
    Also prints a sample of factor_type keys for debugging.
    """
    diagnostics = {}

    if opt is None or not hasattr(opt, "diagnostics_history"):
        return diagnostics

    history = opt.diagnostics_history
    if not history:
        return diagnostics

    # Sanity check: print first few entries to verify factor_type is logged correctly
    print(f"[DEBUG] Diagnostics history sample (first 3 entries):")
    for d in history[:3]:
        print(f"  keys={list(d.keys())}, factor_type={d.get('factor_type')}")

    # Prefer annealed factors (post-Saha), fall back to raw
    factors = [d for d in history if "_annealed" in (d.get("factor_type") or "")]
    if not factors:
        factors = [d for d in history if "_raw" in (d.get("factor_type") or "")]

    if not factors:
        print("[WARN] No matching factors found in diagnostics_history. "
              "Check that factor_type is being set correctly in SaberKFAC.")
        return diagnostics

    print(f"[INFO] Aggregating {len(factors)} diagnostic entries "
          f"(factor_type='{factors[0].get('factor_type')}')")

    diagnostics["max_logdet"] = max(d["log_det"] for d in factors)
    diagnostics["mean_kappa"] = sum(d["kappa"] for d in factors) / len(factors)
    diagnostics["mean_condensation"] = sum(d["k_star"] for d in factors) / len(factors)
    diagnostics["mean_reff"] = sum(d["reff"] for d in factors) / len(factors)

    return diagnostics


def run_training_for_optimizer(opt_name, model, args, tokenized_train, tokenized_eval,
                                tokenizer, data_collator, device, bf16):
    print(f"\n{'='*60}")
    print(f"RUNNING OPTIMIZER: {opt_name}")
    print(f"{'='*60}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    opt = get_optimizer(opt_name, model, args)

    training_args = TrainingArguments(
        output_dir=os.path.join(args.output_dir, opt_name.replace(" ", "_").lower()),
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

    mem_cb = MetricsCallback(tokenizer, {})
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        data_collator=data_collator,
        callbacks=[mem_cb],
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

    # Diagnostics (KFAC/Saber only)
    diagnostics = aggregate_diagnostics(opt)

    return {
        "time": train_time,
        "peak_mem": mem_cb.peak_memory,
        "train_loss": train_res.training_loss,
        "eval_loss": eval_res["eval_loss"],
        "accuracy": accuracy,
        "diagnostics": diagnostics,
    }


def main():
    args = parse_args()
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

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading AG News (sh0416/ag_news)...")
    dataset = load_dataset("sh0416/ag_news")
    dataset_train = dataset["train"]
    dataset_eval = dataset["test"]

    if args.dataset_size > 0:
        dataset_train = dataset_train.select(range(min(args.dataset_size, len(dataset_train))))
    if args.eval_size > 0:
        dataset_eval = dataset_eval.select(range(min(args.eval_size, len(dataset_eval))))

    print(f"Train size: {len(dataset_train)}, Eval size: {len(dataset_eval)}")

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

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    def get_lora_model():
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            torch_dtype=torch.float32,
            attn_implementation="sdpa"
        )
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "v_proj"],
        )
        return get_peft_model(model, lora_config)

    results = {}
    for opt_name in args.optimizers:
        model = get_lora_model()
        res = run_training_for_optimizer(
            opt_name, model, args, tokenized_train, tokenized_eval,
            tokenizer, data_collator, device, bf16,
        )
        results[opt_name] = res
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Final Report
    print("\n" + "=" * 110)
    print(f"{'Optimizer':<15} | {'Acc':<8} | {'Eval Loss':<10} | {'Train Loss':<10} | "
          f"{'Max LogDet':<10} | {'Mean Kappa':<10} | {'Mean k*':<8} | {'Mean r_eff':<10} | {'Time (s)':<10}")
    print("-" * 110)
    for opt in args.optimizers:
        r = results[opt]
        d = r["diagnostics"]
        print(
            f"{opt:<15} | {r['accuracy']:<8.4f} | {r['eval_loss']:<10.4f} | {r['train_loss']:<10.4f} | "
            f"{d.get('max_logdet', 0):<10.2f} | {d.get('mean_kappa', 0):<10.2f} | "
            f"{d.get('mean_condensation', 0):<8.2f} | {d.get('mean_reff', 0):<10.2f} | "
            f"{r['time']:<10.1f}"
        )
    print("=" * 110)


if __name__ == "__main__":
    main()