"""
Comparative fine-tuning of LLaMA-3.2-1B on SQuAD using LoRA.
Compares SABER-KFAC against Baseline AdamW tracking:
- Clock time
- Peak memory usage
- Evaluation Loss (Accuracy substitute for simplicity)

Loads SABER-KFAC from the shared optimizer implementation under src/saber-optim.
"""

import argparse
import os
import sys
import time
import gc
import math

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

SRC_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

from saber_optim_loader import load_saber_kfac
from plot_utils import extract_loss_history, plot_loss_histories

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

SaberKFAC = load_saber_kfac()

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate LoRA on SQuAD (Optimizers Comparison)")
    parser.add_argument("--model-name", type=str, default="google/gemma-2-9b")
    parser.add_argument("--dataset-size", type=int, default=20000, help="Train size")
    parser.add_argument("--eval-size", type=int, default=3000, help="Eval size")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-6) # Safer LR for 9B
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)

    # LoRA config
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)

    parser.add_argument("--output-dir", type=str, default="./squad_lora_eval")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-wandb", action="store_true", help="Enable W&B logging")
    parser.add_argument("--wandb-project", type=str, default="saber-kfac-squad")
    return parser.parse_args()


class MemoryTrackingCallback(TrainerCallback):
    def __init__(self):
        self.peak_memory = 0.0

    def on_step_end(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            mem = torch.cuda.max_memory_allocated() / (1024 ** 2) # MB
            if mem > self.peak_memory:
                self.peak_memory = mem
        elif torch.backends.mps.is_available():
            mem = torch.mps.current_allocated_memory() / (1024 ** 2)
            if mem > self.peak_memory:
                 self.peak_memory = mem

def format_squad_for_clm(examples, tokenizer, max_length: int = 128):
    texts = []
    for ctx, q, a in zip(examples["context"], examples["question"], examples["answers"]):
        ans = a["text"][0] if len(a["text"]) > 0 else "Unknown"
        text = f"Context: {ctx[:200]}\nQuestion: {q}\nAnswer: {ans}"
        texts.append(text)

    tokenized = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
    return tokenized

def get_optimizer(opt_name, model, args):
    if opt_name == "AdamW":
        return None
    elif opt_name == "SGD":
        return None
    elif opt_name == "Shampoo":
        from optims import Shampoo
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        return Shampoo(
            trainable_params, 
            lr=args.learning_rate, 
            momentum=0.9, 
            update_freq=50, 
            max_full_factor_dim=1024
        )
    elif opt_name == "EKFAC":
        from optims import EKFAC
        return EKFAC(
            model,
            lr=args.learning_rate,
            momentum=0.9,
            update_freq=50,
            epsilon=1e-4,
            max_full_factor_dim=1024,
            trainable_only=True,
        )
    elif opt_name == "Vanilla KFAC":
        # Vanilla KFAC: standard inversion, no Saha annealing, no Bose
        return SaberKFAC(
            model,
            lr=args.learning_rate,
            update_freq=10,
            damping=1e-4,
            lp_tail=10.0,            # unused (enable_bose=False) but kept sane
            mass_target=0.7,         # unused (enable_bose=False) but kept sane
            momentum=0.9,
            weight_decay=0.0,
            enable_bose=False,
            alpha_min=1.0,           # no annealing for vanilla
            alpha_max=1.0,
            warmup_steps=0,
            trainable_only=True,
        )
    elif opt_name == "SABER-KFAC":
        # SABER-KFAC: full Saha annealing + Bose condensation.
        # lp_tail=0.01 gave tail_weight=100 >> head_weight~1 (inverted BOSE).
        # lp_tail=10.0 → tail_weight=0.1 < head_weight~1/(eig+1e-4)≈1 for eig~1 ✓
        return SaberKFAC(
            model,
            lr=args.learning_rate,
            update_freq=10,
            damping=1e-4,
            lp_tail=10.0,            # tail_weight=0.1 < typical head_weight~1 ✓
            mass_target=0.7,         # 30% eigenvalues suppressed as tail
            momentum=0.9,
            weight_decay=0.0,
            enable_bose=True,
            alpha_min=0.3,
            alpha_max=1.0,
            warmup_steps=1000,
            trainable_only=True,
        )
    return None


def aggregate_diagnostics(opt):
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

    annealed = [d for d in history if "_annealed" in (d.get("factor_type") or "")]
    factors = annealed if annealed else [d for d in history if "_raw" in (d.get("factor_type") or "")]
    if not factors:
        return diagnostics

    diagnostics["max_logdet"] = max(d["log_det"] for d in factors)
    diagnostics["mean_kappa"] = sum(d["kappa"] for d in factors) / len(factors)
    diagnostics["mean_kstar"] = sum(d["k_star"] for d in factors) / len(factors)
    diagnostics["mean_reff"] = sum(d["reff"] for d in factors) / len(factors)
    return diagnostics


def run_training_for_optimizer(opt_name, model, args, tokenized_train, tokenized_eval, data_collator, use_cpu, bf16):
    print("\n" + "="*50)
    print(f"RUNNING OPTIMIZER: {opt_name}")
    print("="*50)
    
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
    
    opt = get_optimizer(opt_name, model, args)
    
    if args.use_wandb:
        os.environ["WANDB_PROJECT"] = args.wandb_project

    training_args = TrainingArguments(
        output_dir=os.path.join(args.output_dir, opt_name.replace(" ", "_").lower()),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="wandb" if args.use_wandb else "none",
        run_name=f"{args.wandb_project}-{opt_name.replace(' ', '_').lower()}" if args.use_wandb else None,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        max_grad_norm=args.max_grad_norm,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_epsilon=1e-8,
        use_cpu=use_cpu,
        bf16=False,
        fp16=False,
    )
    if opt_name == "AdamW":
        training_args.optim = "adamw_torch"
    elif opt_name == "SGD":
        training_args.optim = "sgd"
        
    mem_cb = MemoryTrackingCallback()
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        data_collator=data_collator,
        callbacks=[mem_cb],
        optimizers=(opt, None) if opt is not None else (None, None)
    )

    start_time = time.time()
    res = trainer.train()
    train_time = time.time() - start_time
    eval_res = trainer.evaluate()
    history = extract_loss_history(trainer.state.log_history)
    
    kfac_metrics = aggregate_diagnostics(opt)

    if args.use_wandb:
        import wandb
        if wandb.run is not None:
            wandb.log({
                "final_max_logdet": kfac_metrics["max_logdet"],
                "final_mean_kappa": kfac_metrics["mean_kappa"],
                "final_mean_kstar": kfac_metrics["mean_kstar"],
                "final_mean_reff": kfac_metrics["mean_reff"],
            })
            wandb.finish()
            
    peak_mem = mem_cb.peak_memory

    return {
        "time": train_time,
        "peak_mem": peak_mem,
        "train_loss": res.training_loss,
        "eval_loss": eval_res['eval_loss'],
        "history": history,
        **kfac_metrics
    }

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Device: {device}")
    use_cpu = device.type == "cpu"
    bf16 = device.type == "cuda"  # Enable bf16 if on CUDA
    
    print(f"Loading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading & tokenizing SQuAD (Train + Eval)...")
    dataset_train = load_dataset("squad", split="train")
    dataset_eval = load_dataset("squad", split="validation")
    
    if args.dataset_size > 0:
        print(f"Selecting first {args.dataset_size} training samples...")
        dataset_train = dataset_train.select(range(min(args.dataset_size, len(dataset_train))))
    if args.eval_size > 0:
        print(f"Selecting first {args.eval_size} evaluation samples...")
        dataset_eval = dataset_eval.select(range(min(args.eval_size, len(dataset_eval))))

    map_kwargs = dict(batched=True, desc="Tokenizing")
    tokenized_train = dataset_train.map(
        lambda ex: format_squad_for_clm(ex, tokenizer, max_length=args.max_length),
        remove_columns=dataset_train.column_names,
        **map_kwargs,
    )
    tokenized_eval = dataset_eval.map(
        lambda ex: format_squad_for_clm(ex, tokenizer, max_length=args.max_length),
         remove_columns=dataset_eval.column_names,
        **map_kwargs,
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    def get_lora_model():
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            torch_dtype=torch.float32,
            attn_implementation="sdpa"
        )
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
            
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "v_proj"]
        )
        peft_model = get_peft_model(model, lora_config)
        peft_model.print_trainable_parameters()
        return peft_model

    optimizers_to_run = ["AdamW", "SGD", "Vanilla KFAC", "SABER-KFAC", "EKFAC", "Shampoo"]
    results = {}

    for opt_name in optimizers_to_run:
        model = get_lora_model()
        res = run_training_for_optimizer(
            opt_name, model, args, tokenized_train, tokenized_eval, data_collator, use_cpu, bf16
        )
        results[opt_name] = res
        
        del model
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    print("\n\n" + "="*80)
    print("COMPARISON RESULTS:")
    print("="*80)
    # Using dynamic spacing for formatted table
    header = f"{'Metric':<20}" + "".join([f" | {opt:<13}" for opt in optimizers_to_run])
    sep = "-" * len(header)
    print(header)
    print(sep)
    
    row_time = f"{'Time (seconds)':<20}" + "".join([f" | {results[opt]['time']:<13.2f}" for opt in optimizers_to_run])
    print(row_time)
    
    if any(results[opt]['peak_mem'] > 0 for opt in optimizers_to_run):
        row_mem = f"{'Peak Memory (MB)':<20}" + "".join([f" | {results[opt]['peak_mem']:<13.2f}" for opt in optimizers_to_run])
        print(row_mem)
        
    row_train = f"{'Train Loss':<20}" + "".join([f" | {results[opt]['train_loss']:<13.4f}" for opt in optimizers_to_run])
    print(row_train)
    
    row_eval = f"{'Eval Loss':<20}" + "".join([f" | {results[opt]['eval_loss']:<13.4f}" for opt in optimizers_to_run])
    print(row_eval)
    
    row_logdet = f"{'Max LogDet':<20}" + "".join([f" | {results[opt].get('max_logdet', 0):<13.2f}" for opt in optimizers_to_run])
    print(row_logdet)
    
    row_kappa = f"{'Mean Kappa':<20}" + "".join([f" | {results[opt].get('mean_kappa', 0):<13.2f}" for opt in optimizers_to_run])
    print(row_kappa)
    
    row_kstar = f"{'Mean k*':<20}" + "".join([f" | {results[opt].get('mean_kstar', 0):<13.2f}" for opt in optimizers_to_run])
    print(row_kstar)
    
    row_reff = f"{'Mean r_eff':<20}" + "".join([f" | {results[opt].get('mean_reff', 0):<13.2f}" for opt in optimizers_to_run])
    print(row_reff)
    print("="*80)

    plot_path = plot_loss_histories(
        {opt: results[opt]["history"] for opt in optimizers_to_run},
        os.path.join(args.output_dir, "squad_loss_curves.png"),
        "SQuAD Training Dynamics",
    )
    print(f"Loss plot saved to: {plot_path}")

if __name__ == "__main__":
    main()
