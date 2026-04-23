"""
Comparative fine-tuning of LLaMA-3.2-1B on SQuAD using LoRA.
Compares SABER-KFAC against Baseline AdamW tracking:
- Clock time
- Peak memory usage
- Evaluation Loss (Accuracy substitute for simplicity)

Modular script: imports SABER-KFAC from saber.optimizer.
"""

import argparse
import os
import sys
import time
import gc

import torch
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

# Ensure the local repository is in path to import saber
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from saber.optimizer import SaberKFAC

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate LoRA on SQuAD (SABER-KFAC vs AdamW)")
    parser.add_argument("--model-name", type=str, default="meta-llama/Llama-3.2-1B")
    parser.add_argument("--dataset-size", type=int, default=20000, help="Train size")
    parser.add_argument("--eval-size", type=int, default=3000, help="Eval size")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)

    # LoRA config
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)

    parser.add_argument("--output-dir", type=str, default="./squad_lora_eval")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-wandb", action="store_true", help="Enable W&B logging")
    parser.add_argument("--wandb-project", type=str, default="saber-kfac-squad")
    return parser.parse_args()


# --- Memory Tracking Callback ---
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
    tokenized["labels"] = [ids[:] for ids in tokenized["input_ids"]]
    return tokenized


class SaberKFACTrainer(Trainer):
    """Custom Trainer using SABER-KFAC"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def create_optimizer(self):
        if self.optimizer is None:
            self.optimizer = SaberKFAC(
                self.model,
                lr=self.args.learning_rate,
                update_freq=50,
                damping=0.01,
                momentum=0.9,
                weight_decay=0.0,
                trainable_only=True,
            )
        return self.optimizer


def main():
    args = parse_args()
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
    dataset_train = load_dataset("squad", split="train").select(range(args.dataset_size))
    dataset_eval = load_dataset("squad", split="validation").select(range(args.eval_size))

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
        model = AutoModelForCausalLM.from_pretrained(args.model_name)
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

    print("\n" + "="*50)
    print("RUNNING BASELINE: AdamW")
    print("="*50)
    
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
    
    model_adamw = get_lora_model()
    if args.use_wandb:
        os.environ["WANDB_PROJECT"] = args.wandb_project

    training_args_adamw = TrainingArguments(
        output_dir=os.path.join(args.output_dir, "adamw"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="wandb" if args.use_wandb else "none",
        run_name=f"{args.wandb_project}-adamw" if args.use_wandb else None,
        learning_rate=args.learning_rate,
        use_cpu=use_cpu,
        bf16=bf16,
        optim="adamw_torch"
    )

    mem_cb_adamw = MemoryTrackingCallback()
    trainer_adamw = Trainer(
        model=model_adamw,
        args=training_args_adamw,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        data_collator=data_collator,
        callbacks=[mem_cb_adamw]
    )

    start_time_adamw = time.time()
    res_adamw = trainer_adamw.train()
    time_adamw = time.time() - start_time_adamw
    eval_res_adamw = trainer_adamw.evaluate()
    
    if args.use_wandb:
        import wandb
        if wandb.run is not None:
            wandb.finish()
    
    del model_adamw, trainer_adamw
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()


    print("\n" + "="*50)
    print("RUNNING SABER-KFAC")
    print("="*50)
    
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
    
    model_saber = get_lora_model()
    training_args_saber = TrainingArguments(
        output_dir=os.path.join(args.output_dir, "saber"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="wandb" if args.use_wandb else "none",
        run_name=f"{args.wandb_project}-saber" if args.use_wandb else None,
        learning_rate=args.learning_rate,
        use_cpu=use_cpu,
        bf16=bf16,
    )

    mem_cb_saber = MemoryTrackingCallback()
    trainer_saber = SaberKFACTrainer(
        model=model_saber,
        args=training_args_saber,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        data_collator=data_collator,
        callbacks=[mem_cb_saber]
    )

    start_time_saber = time.time()
    res_saber = trainer_saber.train()
    time_saber = time.time() - start_time_saber
    eval_res_saber = trainer_saber.evaluate()

    if args.use_wandb:
        import wandb
        if wandb.run is not None:
             kfac_metrics = {"logdet_kstar": 0.0, "k_condensation": 0.0}
             if hasattr(trainer_saber.optimizer, "get_final_metrics"):
                 kfac_metrics = trainer_saber.optimizer.get_final_metrics()
             
             wandb.log({
                 "final_logdet_kstar": kfac_metrics["logdet_kstar"],
                 "final_k_condensation": kfac_metrics["k_condensation"]
             })
             wandb.finish()

    saber_metrics = {"logdet_kstar": 0.0, "k_condensation": 0.0}
    if hasattr(trainer_saber.optimizer, "get_final_metrics"):
        saber_metrics = trainer_saber.optimizer.get_final_metrics()


    print("\n\n" + "="*50)
    print("COMPARISON RESULTS:")
    print("="*50)
    print(f"{'Metric':<20} | {'AdamW':<15} | {'SABER-KFAC':<15}")
    print("-" * 55)
    print(f"{'Time (seconds)':<20} | {time_adamw:<15.2f} | {time_saber:<15.2f}")
    if mem_cb_adamw.peak_memory > 0:
        print(f"{'Peak Memory (MB)':<20} | {mem_cb_adamw.peak_memory:<15.2f} | {mem_cb_saber.peak_memory:<15.2f}")
    print(f"{'Train Loss':<20} | {res_adamw.training_loss:<15.4f} | {res_saber.training_loss:<15.4f}")
    print(f"{'Eval Loss':<20} | {eval_res_adamw['eval_loss']:<15.4f} | {eval_res_saber['eval_loss']:<15.4f}")
    print(f"{'logdet/k*':<20} | {'0.00':<15} | {saber_metrics['logdet_kstar']:<15.2f}")
    print(f"{'k condensation':<20} | {'0.00':<15} | {saber_metrics['k_condensation']:<15.2f}")
    print("=" * 55)


if __name__ == "__main__":
    main()

