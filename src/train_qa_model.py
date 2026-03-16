"""
Fine-tune a tiny LLaMA model on SQuAD with HuggingFace Trainer
using SABER-KFAC as the optimizer.
"""

import argparse
import json
import os

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from run_utils import prepare_run_dir
from saber_optim_loader import load_saber_kfac

SaberKFAC = load_saber_kfac()

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a tiny LLaMA on SQuAD with SABER-KFAC")
    parser.add_argument("--model-name", type=str, default="JackFram/llama-68m")
    parser.add_argument("--tokenizer-name", type=str, default="hf-internal-testing/llama-tokenizer")
    parser.add_argument("--dataset-size", type=int, default=80)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--dataset-num-proc", type=int, default=1)

    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--update-freq", type=int, default=50)
    parser.add_argument("--damping", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-full-factor-dim", type=int, default=2048)
    parser.add_argument("--disable-bose", action="store_true")

    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--mixed-precision", type=str, default="bf16", choices=["none", "bf16", "fp16"])
    parser.add_argument("--gradient-checkpointing", action="store_true")

    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--dataloader-num-workers", type=int, default=2)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=1)
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but not available. Use --device auto or --device cpu.")
    return torch.device(device_arg)


def format_squad_for_clm(examples, tokenizer, max_length: int = 128):
    texts = []
    for ctx, q, a in zip(examples["context"], examples["question"], examples["answers"]):
        ans = a["text"][0] if len(a["text"]) > 0 else ""
        text = f"Context: {ctx[:200]}\nQuestion: {q}\nAnswer: {ans}"
        texts.append(text)

    tokenized = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
    tokenized["labels"] = [ids[:] for ids in tokenized["input_ids"]]
    return tokenized


class SaberKFACTrainer(Trainer):
    def __init__(self, *args, saber_kwargs=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._saber_kwargs = saber_kwargs or {}

    def create_optimizer(self):
        if self.optimizer is None:
            self.optimizer = SaberKFAC(
                self.model,
                lr=self.args.learning_rate,
                update_freq=self._saber_kwargs.get("update_freq", 50),
                damping=self._saber_kwargs.get("damping", 0.01),
                momentum=self._saber_kwargs.get("momentum", 0.9),
                weight_decay=self._saber_kwargs.get("weight_decay", 0.0),
                max_full_factor_dim=self._saber_kwargs.get("max_full_factor_dim", 2048),
                enable_bose=self._saber_kwargs.get("enable_bose", True),
                trainable_only=True,
            )
        return self.optimizer


def main():
    args = parse_args()
    run_dir = prepare_run_dir("qa_model")
    print(f"Run directory: {run_dir}")

    torch.manual_seed(args.seed)

    device = resolve_device(args.device)
    use_cpu = device.type != "cuda"

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    output_dir = args.output_dir if args.output_dir is not None else str(run_dir / "trainer_output")

    print(f"Device: {device}")
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(args.model_name)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    print("Loading & tokenizing SQuAD...")
    dataset = load_dataset("squad", split="train").select(range(args.dataset_size))

    map_kwargs = dict(
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing SQuAD",
    )
    if args.dataset_num_proc > 1:
        map_kwargs["num_proc"] = args.dataset_num_proc

    tokenized_ds = dataset.map(
        lambda ex: format_squad_for_clm(ex, tokenizer, max_length=args.max_length),
        **map_kwargs,
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    bf16 = args.mixed_precision == "bf16" and device.type == "cuda"
    fp16 = args.mixed_precision == "fp16" and device.type == "cuda"

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        logging_steps=args.logging_steps,
        save_strategy="no",
        report_to="none",
        learning_rate=args.learning_rate,
        use_cpu=use_cpu,
        bf16=bf16,
        fp16=fp16,
        dataloader_num_workers=args.dataloader_num_workers,
        gradient_checkpointing=args.gradient_checkpointing,
    )

    saber_kwargs = {
        "update_freq": args.update_freq,
        "damping": args.damping,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "max_full_factor_dim": args.max_full_factor_dim,
        "enable_bose": not args.disable_bose,
    }

    trainer = SaberKFACTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds,
        data_collator=data_collator,
        saber_kwargs=saber_kwargs,
    )

    print("\n=== Training with SABER-KFAC via HF Trainer ===")
    train_result = trainer.train()

    print("\n=== Training Complete ===")
    print(f"  Training Loss: {train_result.training_loss:.4f}")
    metrics = train_result.metrics
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    log_history = trainer.state.log_history
    losses = [entry["loss"] for entry in log_history if "loss" in entry]

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 6))
    plt.plot(losses, linewidth=2, color="#2ECC71", label="SABER-KFAC")
    plt.title(f"SABER-KFAC on SQuAD ({args.model_name})", fontsize=14)
    plt.xlabel("Training Steps")
    plt.ylabel("Training Loss")
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plot_path = run_dir / "squad_llama_optimizer_comparison.png"
    plt.savefig(plot_path, dpi=150)
    print(f"\nPlot saved to {plot_path}")

    summary = {
        "run_dir": str(run_dir),
        "output_dir": output_dir,
        "model_name": args.model_name,
        "training_loss": float(train_result.training_loss),
        "metrics": {k: float(v) if isinstance(v, (int, float)) else str(v) for k, v in metrics.items()},
    }
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
