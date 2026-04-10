"""
QA Fine-tuning: LLaMA 3.1-8B-Instruct on SQuAD
================================================
Fine-tunes on SQuAD as standard causal LM (full-sequence next-token loss), using
the same string format and ``DataCollatorForLanguageModeling`` pattern as
``train_gemma_squad.py`` (see ``squad_clm_data.format_squad_for_clm``).

Training is driven by Hugging Face ``Trainer``: ``TrainingArguments`` for AMP,
gradient accumulation, logging, and checkpointing; optional custom optimizers
via ``optimizers=``.

Metrics tracked
---------------
  Training (via Trainer logs):
    - loss             cross-entropy (Trainer-reported)
    - grad_norm        when max_grad_norm is finite and > 0 (HF computes it)
  Validation (per epoch):
    - eval_loss        CLM eval loss
    - eval_ppl         exp(eval_loss)

Requires: torch, transformers, datasets, peft, matplotlib
    pip install transformers datasets peft matplotlib
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Optional

import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from profiler_toolbox import create_profiler_session, should_profile_optimizer
from run_utils import prepare_run_dir
from squad_clm_data import format_squad_for_clm
from train_script_utils import parse_runtime_args_with_profiler, plot_two_panel_metrics

# ═══════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════
# Options: adamw, saber
OPTIMIZERS_TO_RUN = ["saber"]

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

USE_LORA = True
LORA_RANK = 16
LORA_ALPHA = 32.0
LORA_TARGET_MODULES = ["q_proj", "v_proj"]
GRADIENT_CHECKPOINTING = True

DATASET_SIZE = 10000
EVAL_SIZE = 500
MAX_LENGTH = 256

EPOCHS = 1
BATCH_SIZE = 4
EVAL_BATCH_SIZE = 8
GRAD_ACCUM = 4
MIXED_PRECISION = "bf16"
LOG_INTERVAL = 10

NUM_WORKERS = min(4, os.cpu_count() or 1)
PREFETCH_FACTOR = 2
PIN_MEMORY = True

ADAMW_LR = 2e-5
ADAMW_WEIGHT_DECAY = 0.01

SABER_LR = 1e-5
SABER_DAMPING = 0.1
SABER_UPDATE_FREQ = 50
SABER_MOMENTUM = 0.9
SABER_WEIGHT_DECAY = 0.01
SABER_WARMUP_STEPS = 200
SABER_MAX_FULL_FACTOR_DIM = 1024
SABER_ENABLE_BOSE = True

KFAC_LR = 1e-4
KFAC_DAMPING = 0.1
KFAC_UPDATE_FREQ = 50
KFAC_MOMENTUM = 0.9
KFAC_WEIGHT_DECAY = 0.01
KFAC_WARMUP_STEPS = 200
KFAC_MAX_FULL_FACTOR_DIM = 2048

SEED = 1
DEVICE = "auto"
SAVE_PLOT = "qa_optimizer_comparison.png"
SAVE_METRICS = "qa_metrics.json"

# Large value: HF still runs clip_grad_norm_ and reports grad_norm without
# effectively clipping (matches prior manual loop, which did not clip).
MAX_GRAD_NORM_REPORT = 1e9

OPTIMIZER_COLORS = {
    "adamw": "#3498DB",
    "kfac": "#F39C12",
    "saber": "#2ECC71",
}


# ═══════════════════════════════════════════════════════════════════════════
# MODEL + LORA
# ═══════════════════════════════════════════════════════════════════════════


def load_tokenizer():
    print(f"Loading tokenizer: {MODEL_NAME}")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model_for_trainer(tokenizer=None):
    if tokenizer is None:
        print(f"Loading tokenizer and model: {MODEL_NAME}")
        tokenizer = load_tokenizer()
    else:
        print(f"Loading model: {MODEL_NAME}")

    torch_dtype = torch.bfloat16 if MIXED_PRECISION == "bf16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch_dtype)
    if GRADIENT_CHECKPOINTING:
        model.gradient_checkpointing_enable()

    total = sum(p.numel() for p in model.parameters())
    print(f"Model loaded: {total:,} parameters")
    return model, tokenizer


def apply_lora(model):
    from peft import LoraConfig, TaskType, get_peft_model

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.0,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.enable_input_require_grads()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"LoRA applied (rank={LORA_RANK}, alpha={LORA_ALPHA}) | "
        f"Trainable: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)"
    )
    return model


# ═══════════════════════════════════════════════════════════════════════════
# OPTIMIZER FACTORY
# ═══════════════════════════════════════════════════════════════════════════


def validate_saber_coverage(model):
    supported = set()
    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Conv2d, nn.LayerNorm, nn.Embedding)):
            w = getattr(module, "weight", None)
            b = getattr(module, "bias", None)
            if w is not None and w.requires_grad:
                supported.add(id(w))
            if b is not None and b.requires_grad:
                supported.add(id(b))

    uncovered = [
        n
        for n, p in model.named_parameters()
        if p.requires_grad and id(p) not in supported
    ]
    if uncovered:
        preview = ", ".join(uncovered[:8])
        if len(uncovered) > 8:
            preview += f", ... (+{len(uncovered) - 8} more)"
        raise ValueError(f"Unsupported trainable params ({len(uncovered)}): {preview}")


def build_optimizer(model, opt_name: str):
    if opt_name == "adamw":
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=ADAMW_LR,
            weight_decay=ADAMW_WEIGHT_DECAY,
        )
        hp = {"lr": ADAMW_LR, "weight_decay": ADAMW_WEIGHT_DECAY}
        return opt, hp

    from saber_optim_loader import load_saber_kfac

    SaberKFAC = load_saber_kfac()

    if opt_name == "saber":
        validate_saber_coverage(model)
        opt = SaberKFAC(
            model,
            lr=SABER_LR,
            damping=SABER_DAMPING,
            update_freq=SABER_UPDATE_FREQ,
            momentum=SABER_MOMENTUM,
            weight_decay=SABER_WEIGHT_DECAY,
            warmup_steps=SABER_WARMUP_STEPS,
            enable_bose=SABER_ENABLE_BOSE,
            max_full_factor_dim=SABER_MAX_FULL_FACTOR_DIM,
            trainable_only=True,
            lora_only=True,
        )
        hp = {
            "lr": SABER_LR,
            "damping": SABER_DAMPING,
            "update_freq": SABER_UPDATE_FREQ,
            "momentum": SABER_MOMENTUM,
            "weight_decay": SABER_WEIGHT_DECAY,
            "warmup_steps": SABER_WARMUP_STEPS,
            "enable_bose": SABER_ENABLE_BOSE,
        }
        return opt, hp

    if opt_name == "kfac":
        validate_saber_coverage(model)
        opt = SaberKFAC(
            model,
            lr=KFAC_LR,
            damping=KFAC_DAMPING,
            update_freq=KFAC_UPDATE_FREQ,
            momentum=KFAC_MOMENTUM,
            weight_decay=KFAC_WEIGHT_DECAY,
            warmup_steps=KFAC_WARMUP_STEPS,
            enable_bose=False,
            max_full_factor_dim=KFAC_MAX_FULL_FACTOR_DIM,
            trainable_only=True,
            lora_only=True,
        )
        hp = {
            "lr": KFAC_LR,
            "damping": KFAC_DAMPING,
            "update_freq": KFAC_UPDATE_FREQ,
            "momentum": KFAC_MOMENTUM,
            "weight_decay": KFAC_WEIGHT_DECAY,
            "warmup_steps": KFAC_WARMUP_STEPS,
            "enable_bose": False,
        }
        return opt, hp

    raise ValueError(f"Unknown optimizer: {opt_name}")


# ═══════════════════════════════════════════════════════════════════════════
# TRAINER + CALLBACKS
# ═══════════════════════════════════════════════════════════════════════════


class ProfilerOptimizerStepCallback(TrainerCallback):
    """Keeps profiler step counter in sync with HF optimizer steps."""

    def __init__(self, profiler):
        self.profiler = profiler

    def on_step_end(self, args, state, control, **kwargs):
        self.profiler.on_optimizer_step()
        return control


class QAMetricsHistoryCallback(TrainerCallback):
    """Rebuilds the per-log / per-epoch series used by plots and JSON export."""

    def __init__(self):
        self.train_losses: list[float] = []
        self.grad_norms: list[float] = []
        self.step_times: list[float] = []
        self.val_losses: list[float] = []
        self.val_ppls: list[float] = []
        self._t0: float = 0.0

    def on_train_begin(self, args, state, control, **kwargs):
        self._t0 = time.time()
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return control
        if "loss" in logs:
            self.train_losses.append(float(logs["loss"]))
            self.step_times.append(time.time() - self._t0)
        if "grad_norm" in logs and logs["grad_norm"] is not None:
            self.grad_norms.append(float(logs["grad_norm"]))
        return control

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics:
            return control
        if "eval_loss" in metrics:
            self.val_losses.append(float(metrics["eval_loss"]))
        if "eval_ppl" in metrics:
            self.val_ppls.append(float(metrics["eval_ppl"]))
        elif "eval_loss" in metrics:
            self.val_ppls.append(min(math.exp(metrics["eval_loss"]), 1e6))
        return control


def run_training_trainer(
    model,
    tokenizer,
    train_dataset,
    eval_dataset,
    data_collator,
    optimizer: Optional[torch.optim.Optimizer],
    device: torch.device,
    profiler,
    output_dir: str,
    opt_name: str,
) -> dict:
    use_cpu = device.type == "cpu"
    bf16 = MIXED_PRECISION == "bf16" and device.type == "cuda"
    fp16 = MIXED_PRECISION == "fp16" and device.type == "cuda"

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=ADAMW_LR if opt_name == "adamw" else 1e-4,
        logging_steps=LOG_INTERVAL,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="none",
        seed=SEED,
        use_cpu=use_cpu,
        bf16=bf16,
        fp16=fp16,
        max_grad_norm=MAX_GRAD_NORM_REPORT,
        dataloader_num_workers=NUM_WORKERS,
        dataloader_prefetch_factor=PREFETCH_FACTOR if NUM_WORKERS > 0 else None,
        dataloader_pin_memory=PIN_MEMORY and device.type == "cuda",
        dataloader_drop_last=True,
        gradient_checkpointing=GRADIENT_CHECKPOINTING,
    )

    if opt_name == "adamw":
        training_args.optim = "adamw_torch"
        training_args.weight_decay = ADAMW_WEIGHT_DECAY
        training_args.learning_rate = ADAMW_LR
        optimizers = (None, None)
    else:
        optimizers = (optimizer, None)

    metrics_cb = QAMetricsHistoryCallback()
    callbacks = [metrics_cb, ProfilerOptimizerStepCallback(profiler)]

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        callbacks=callbacks,
        optimizers=optimizers,
    )

    active_opt = trainer.optimizer if opt_name == "adamw" else optimizer
    if active_opt is not None:
        profiler.attach_optimizer(active_opt)

    t0 = time.time()
    train_out = trainer.train()
    total_time = time.time() - t0

    diag_summary = None
    if optimizer is not None and hasattr(optimizer, "print_diagnostics_summary"):
        diag_summary = optimizer.print_diagnostics_summary()

    vm = metrics_cb
    return {
        "train_losses": vm.train_losses,
        "grad_norms": vm.grad_norms,
        "val_losses": vm.val_losses,
        "val_ppls": vm.val_ppls,
        "step_times": vm.step_times,
        "total_time": total_time,
        "final_val_loss": vm.val_losses[-1] if vm.val_losses else 0.0,
        "final_val_ppl": vm.val_ppls[-1] if vm.val_ppls else 0.0,
        "trainer_reported_train_loss": getattr(train_out, "training_loss", None),
        "diagnostics_summary": diag_summary,
    }


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════


def main():
    args = parse_runtime_args_with_profiler("QA model training")
    run_dir = prepare_run_dir("qa")
    print(f"Run directory: {run_dir}")

    global SAVE_PLOT, SAVE_METRICS
    SAVE_PLOT = str(run_dir / "qa_optimizer_comparison.png")
    SAVE_METRICS = str(run_dir / "qa_metrics.json")

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cuda.matmul.allow_tf32 = True

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if DEVICE == "auto"
        else torch.device(DEVICE)
    )
    print(f"Device: {device}")

    print("Loading SQuAD (train + validation splits)...")
    full_train = load_dataset("squad", split="train")
    full_eval = load_dataset("squad", split="validation")
    dataset_train = full_train.select(range(min(DATASET_SIZE, len(full_train))))
    dataset_eval = full_eval.select(range(min(EVAL_SIZE, len(full_eval))))
    print(f"Train: {len(dataset_train):,}  Val: {len(dataset_eval):,}")

    tokenizer = load_tokenizer()
    map_kwargs = dict(batched=True, desc="Tokenizing")
    train_dataset = dataset_train.map(
        lambda ex: format_squad_for_clm(ex, tokenizer, max_length=MAX_LENGTH),
        remove_columns=dataset_train.column_names,
        **map_kwargs,
    )
    eval_dataset = dataset_eval.map(
        lambda ex: format_squad_for_clm(ex, tokenizer, max_length=MAX_LENGTH),
        remove_columns=dataset_eval.column_names,
        **map_kwargs,
    )
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    results = {}
    for opt_name in OPTIMIZERS_TO_RUN:
        print(f"\n{'=' * 60}")
        print(f"  Optimizer: {opt_name.upper()}")
        print(f"{'=' * 60}")

        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)

        model, _ = load_model_for_trainer(tokenizer=tokenizer)
        if USE_LORA:
            model = apply_lora(model)

        if opt_name == "adamw":
            hp = {"lr": ADAMW_LR, "weight_decay": ADAMW_WEIGHT_DECAY}
            custom_optimizer = None
        else:
            custom_optimizer, hp = build_optimizer(model, opt_name)
        print("\n  Hyperparams:")
        for k, v in sorted(hp.items()):
            print(f"    {k}: {v}")
        print()

        profile_this = args.enable_profiler and should_profile_optimizer(
            opt_name, args.profile_optimizer_names
        )
        profiler = create_profiler_session(
            enabled=profile_this,
            device=device,
            run_dir=run_dir,
            label=opt_name,
            config_path=args.profiler_config,
        )

        out_subdir = run_dir / f"trainer_{opt_name.replace(' ', '_')}"
        out_subdir.mkdir(parents=True, exist_ok=True)

        metrics = run_training_trainer(
            model,
            tokenizer,
            train_dataset,
            eval_dataset,
            data_collator,
            custom_optimizer,
            device,
            profiler,
            output_dir=str(out_subdir),
            opt_name=opt_name,
        )
        profiler.finalize()
        results[opt_name] = metrics

        print(
            f"\n[{opt_name}] "
            f"ValLoss {metrics['final_val_loss']:.4f} | "
            f"ValPPL {metrics['final_val_ppl']:.1f} | "
            f"Time {metrics['total_time']:.1f}s"
        )

        del model
        if custom_optimizer is not None:
            del custom_optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n{'=' * 70}")
    print(f"  {'Opt':<10} {'ValLoss':>9} {'ValPPL':>9} {'Time':>9}")
    print(f"  {'-' * 10} {'-' * 9} {'-' * 9} {'-' * 9}")
    for name, m in results.items():
        print(
            f"  {name:<10} "
            f"{m['final_val_loss']:>9.4f} "
            f"{m['final_val_ppl']:>9.1f} "
            f"{m['total_time']:>8.1f}s"
        )
    print(f"{'=' * 70}")

    model_label = MODEL_NAME.split("/")[-1]
    lora_label = f"LoRA r={LORA_RANK}" if USE_LORA else "Full Fine-tune"
    plot_two_panel_metrics(
        results,
        save_plot=SAVE_PLOT,
        suptitle=f"SQuAD CLM: {model_label} ({lora_label})",
        left_metric="train_losses",
        left_title="Training Loss (CLM)",
        left_xlabel="Log step index",
        left_ylabel="Cross-Entropy Loss",
        right_metric="val_losses",
        right_title="Validation Loss (CLM)",
        right_xlabel="Epoch",
        right_ylabel="Cross-Entropy Loss",
        optimizer_colors=OPTIMIZER_COLORS,
    )

    serializable = {
        k: {
            kk: vv
            for kk, vv in v.items()
            if kk != "trainer_reported_train_loss" or vv is not None
        }
        for k, v in results.items()
    }
    with open(SAVE_METRICS, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"Metrics saved -> {SAVE_METRICS}")


if __name__ == "__main__":
    main()
