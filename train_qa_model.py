"""
Fine-tune a tiny LLaMA model on SQuAD using HuggingFace Trainer
with SABER-KFAC as the optimizer.
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# NOW your import will work
from saber.optimizer import SaberKFAC

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from datasets import load_dataset


def format_squad_for_clm(examples, tokenizer, max_length=128):
    """Format SQuAD examples as 'Context: ... Question: ... Answer: ...' prompts."""
    texts = []
    for ctx, q, a in zip(examples["context"], examples["question"], examples["answers"]):
        ans = a["text"][0] if len(a["text"]) > 0 else ""
        text = f"Context: {ctx[:200]}\nQuestion: {q}\nAnswer: {ans}"
        texts.append(text)
    tokenized = tokenizer(
        texts, padding="max_length", truncation=True, max_length=max_length
    )
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized


class SaberKFACTrainer(Trainer):
    """Custom Trainer that uses SABER-KFAC as the optimizer."""

    def create_optimizer(self):
        if self.optimizer is None:
            self.optimizer = SaberKFAC(
                self.model,
                lr=self.args.learning_rate,
                update_freq=10,
                enable_bose=True,
            )
        return self.optimizer


def main():
    model_name = "JackFram/llama-68m"
    tokenizer_name = "hf-internal-testing/llama-tokenizer"

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(model_name)

    print("Loading & tokenizing SQuAD...")
    dataset = load_dataset("squad", split="train").select(range(80))
    tokenized_ds = dataset.map(
        lambda ex: format_squad_for_clm(ex, tokenizer),
        batched=True,
        remove_columns=dataset.column_names,
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    output_dir = "./squad_saber_output"
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        learning_rate=5e-4,
        use_cpu=True,
    )

    trainer = SaberKFACTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds,
        data_collator=data_collator,
    )

    print("\n=== Training with SABER-KFAC via HF Trainer ===")
    train_result = trainer.train()

    print("\n=== Training Complete ===")
    print(f"  Training Loss: {train_result.training_loss:.4f}")
    metrics = train_result.metrics
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # Save loss log
    log_history = trainer.state.log_history
    losses = [entry["loss"] for entry in log_history if "loss" in entry]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 6))
    plt.plot(losses, linewidth=2, color="#2ECC71", label="SABER-KFAC")
    plt.title(f"SABER-KFAC on SQuAD ({model_name})", fontsize=14)
    plt.xlabel("Training Steps")
    plt.ylabel("Training Loss")
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plot_path = os.path.join(os.path.dirname(__file__), "squad_llama_optimizer_comparison.png")
    plt.savefig(plot_path, dpi=150)
    print(f"\nPlot saved to {plot_path}")


if __name__ == "__main__":
    main()