"""
Image Captioning: BLIP on Flickr30k (full fine-tune).
Tracks train_loss, BLEU-4, and optimizer diagnostics (Max LogDet, Mean Kappa, Mean k*, Mean r_eff).
Saves full model checkpoints at mid-training and end of training.
Follows the same reporting pattern as ag_news.py / snli.py / squad.py.

Note: PEFT LoRA is not used here because BLIP's custom seq2seq architecture (fused qkv vision
encoder + BERT text decoder) is incompatible with PeftModelForSeq2SeqLM's forward injection.
Full fine-tuning is feasible at ~224M params.
"""
import gc
import os
import sys
import time

# Must be set before any HuggingFace library is imported to redirect the cache
# away from NFS mounts (avoids stale file handle errors on remote workspaces).
os.environ["HF_HOME"] = "/tmp/hf_home"

import torch
from datasets import load_dataset
from torch.utils.data import Dataset
from transformers import (
    BlipForConditionalGeneration,
    BlipProcessor,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from saber_optim_loader import load_saber_kfac

SaberKFAC = load_saber_kfac()

# ==============================================================================
# CONFIG
# ==============================================================================

OPTIMIZERS_TO_RUN = ["sgd"]

MODEL_CHECKPOINT = "Salesforce/blip-image-captioning-base"
DATASET_NAME = "AnyModal/flickr30k"
CAPTION_FIELD = "original_alt_text"
CAPTIONS_PER_IMAGE = 5

MAX_TRAIN_SAMPLES = None
MAX_VAL_SAMPLES = 500
MAX_CAPTION_LENGTH = 64

EPOCHS = 1
BATCH_SIZE = 32
EVAL_BATCH_SIZE = 16
GRAD_ACCUM = 3
MIXED_PRECISION = "bf16"
LOG_INTERVAL = 1

EVAL_GEN_SAMPLES = 200
MAX_NEW_TOKENS = 30
NUM_BEAMS = 3

NUM_WORKERS = min(4, os.cpu_count() or 1)
PREFETCH_FACTOR = 2
PIN_MEMORY = True
SEED = 1

OUTPUT_DIR = "./image_captioning_no_bose"

ADAMW_LR = 2e-5
ADAMW_WEIGHT_DECAY = 0.01

SGD_LR = 2e-5
SGD_MOMENTUM = 0.9
SGD_WEIGHT_DECAY = 0.01
SGD_NESTEROV = True

SABER_LR = 5e-6
SABER_DAMPING = 0.01
SABER_UPDATE_FREQ = 20
SABER_MOMENTUM = 0.9
SABER_WEIGHT_DECAY = 0.01
SABER_WARMUP_STEPS = 500
SABER_MAX_FULL_FACTOR_DIM = 1024
SABER_ENABLE_BOSE = False
SABER_LP_TAIL = 10.0
SABER_MASS_TARGET = 0.7

KFAC_LR = 5e-6
KFAC_DAMPING = 0.01
KFAC_UPDATE_FREQ = 20
KFAC_MOMENTUM = 0.9
KFAC_WEIGHT_DECAY = 0.01
KFAC_WARMUP_STEPS = 500
KFAC_MAX_FULL_FACTOR_DIM = 1024

SHAMPOO_LR = 5e-6
SHAMPOO_MOMENTUM = 0.9
SHAMPOO_WEIGHT_DECAY = 0.01
SHAMPOO_UPDATE_FREQ = 20
SHAMPOO_EPSILON = 1e-4
SHAMPOO_MAX_FULL_FACTOR_DIM = 1024

# ==============================================================================
# DIAGNOSTICS
# ==============================================================================


def aggregate_diagnostics(opt) -> dict:
    """Aggregate optimizer diagnostics — same contract as LLM scripts."""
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
    diagnostics["mean_reff"] = sum(d.get("reff", 0.0) for d in factors) / len(factors)
    return diagnostics


# ==============================================================================
# DATASET
# ==============================================================================


class Flickr30kCaptionDataset(Dataset):
    def __init__(self, hf_dataset, processor):
        self.processor = processor
        self.pairs: list[tuple] = []
        for item in hf_dataset:
            img = item["image"].convert("RGB")
            for cap in item[CAPTION_FIELD][:CAPTIONS_PER_IMAGE]:
                self.pairs.append((img, cap))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        image, caption = self.pairs[idx]
        enc = self.processor(
            images=image,
            text=caption,
            padding="max_length",
            truncation=True,
            max_length=MAX_CAPTION_LENGTH,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"][0]
        attention_mask = enc["attention_mask"][0]
        pixel_values = enc["pixel_values"][0]
        labels = input_ids.clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "labels": labels,
        }


class Flickr30kEvalData:
    def __init__(self, hf_dataset):
        self.images: list = []
        self.references: list[list[str]] = []
        for item in hf_dataset:
            self.images.append(item["image"].convert("RGB"))
            self.references.append(item[CAPTION_FIELD][:CAPTIONS_PER_IMAGE])


def collate_fn(batch: list[dict]) -> dict:
    return {k: torch.stack([item[k] for item in batch]) for k in batch[0]}


# ==============================================================================
# BLEU EVALUATION
# ==============================================================================


@torch.no_grad()
def compute_bleu(model, processor, eval_data: Flickr30kEvalData, device, use_amp, amp_dtype) -> dict:
    try:
        import sacrebleu
    except ImportError:
        print("  sacrebleu not installed -> skipping BLEU. pip install sacrebleu")
        return {"bleu1": 0.0, "bleu2": 0.0, "bleu3": 0.0, "bleu4": 0.0}

    model.eval()
    n = min(EVAL_GEN_SAMPLES, len(eval_data.images))
    hypotheses: list[str] = []

    for img_idx in range(n):
        enc = processor(images=eval_data.images[img_idx], return_tensors="pt").to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out_ids = model.generate(
                pixel_values=enc["pixel_values"],
                max_new_tokens=MAX_NEW_TOKENS,
                num_beams=NUM_BEAMS,
                no_repeat_ngram_size=2,
                length_penalty=0.8,
                early_stopping=True,
            )
        hypotheses.append(processor.decode(out_ids[0], skip_special_tokens=True))

    refs_transposed = [
        [eval_data.references[i][ref_idx] for i in range(n)]
        for ref_idx in range(CAPTIONS_PER_IMAGE)
    ]
    bleu_scores = {
        f"bleu{ng}": sacrebleu.metrics.BLEU(max_ngram_order=ng)
        .corpus_score(hypotheses, refs_transposed)
        .score
        for ng in range(1, 5)
    }
    model.train()
    return bleu_scores


# ==============================================================================
# CALLBACKS
# ==============================================================================


class CaptionCallback(TrainerCallback):
    def __init__(self, model, processor, eval_data, device, use_amp, amp_dtype):
        self.model = model
        self.processor = processor
        self.eval_data = eval_data
        self.device = device
        self.use_amp = use_amp
        self.amp_dtype = amp_dtype
        self.train_losses: list[float] = []
        self.bleu_scores: list[dict] = []
        self.peak_memory: float = 0.0

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.train_losses.append(float(logs["loss"]))
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            mem = torch.cuda.max_memory_allocated() / (1024 ** 2)
            if mem > self.peak_memory:
                self.peak_memory = mem
        return control

    def on_epoch_end(self, args, state, control, **kwargs):
        print(f"\n  Computing BLEU on {EVAL_GEN_SAMPLES} val images...")
        scores = compute_bleu(self.model, self.processor, self.eval_data,
                              self.device, self.use_amp, self.amp_dtype)
        self.bleu_scores.append(scores)
        print(
            f"  BLEU-1={scores['bleu1']:.1f}  BLEU-2={scores['bleu2']:.1f}  "
            f"BLEU-3={scores['bleu3']:.1f}  BLEU-4={scores['bleu4']:.1f}"
        )
        return control


class AdapterCheckpointCallback(TrainerCallback):
    """Saves LoRA adapter weights at the midpoint and at the end of training."""

    def __init__(self, model, output_dir: str):
        self.model = model
        self.output_dir = output_dir
        self._total_steps: int | None = None
        self._mid_saved = False

    def on_train_begin(self, args, state, control, **kwargs):
        self._total_steps = state.max_steps
        mid = self._total_steps // 2
        print(
            f"\n[AdapterCheckpoint] Training for {self._total_steps} steps. "
            f"Mid-checkpoint at step {mid}."
        )
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if self._mid_saved or self._total_steps is None:
            return control
        if state.global_step >= self._total_steps // 2:
            save_path = os.path.join(self.output_dir, "checkpoint_mid")
            self.model.save_pretrained(save_path)
            print(
                f"\n[AdapterCheckpoint] Mid-training adapter saved "
                f"(step {state.global_step}/{self._total_steps}) -> {save_path}"
            )
            self._mid_saved = True
        return control

    def on_train_end(self, args, state, control, **kwargs):
        save_path = os.path.join(self.output_dir, "checkpoint_final")
        self.model.save_pretrained(save_path)
        print(
            f"\n[AdapterCheckpoint] Final adapter saved "
            f"(step {state.global_step}) -> {save_path}"
        )
        return control


# ==============================================================================
# MODEL
# ==============================================================================


def build_model(device: torch.device, bf16: bool):
    model = BlipForConditionalGeneration.from_pretrained(
        MODEL_CHECKPOINT,
        torch_dtype=torch.bfloat16 if bf16 else torch.float32,
    ).to(device)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {total:,} || all params: {total:,} || trainable%: 100.00")
    return model


# ==============================================================================
# OPTIMIZER
# ==============================================================================


def get_optimizer(opt_name: str, model):
    if opt_name == "adamw":
        return torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=ADAMW_LR,
            weight_decay=ADAMW_WEIGHT_DECAY,
        )
    if opt_name == "sgd":
        return torch.optim.SGD(
            [p for p in model.parameters() if p.requires_grad],
            lr=SGD_LR, momentum=SGD_MOMENTUM, weight_decay=SGD_WEIGHT_DECAY,
            nesterov=SGD_NESTEROV,
        )
    if opt_name == "saber":
        return SaberKFAC(
            model,
            lr=SABER_LR, damping=SABER_DAMPING, lp_tail=SABER_LP_TAIL,
            mass_target=SABER_MASS_TARGET, update_freq=SABER_UPDATE_FREQ,
            momentum=SABER_MOMENTUM, weight_decay=SABER_WEIGHT_DECAY,
            warmup_steps=SABER_WARMUP_STEPS, enable_bose=SABER_ENABLE_BOSE,
            max_full_factor_dim=SABER_MAX_FULL_FACTOR_DIM,
            enable_diagnostics=True, diagnostics_interval=SABER_UPDATE_FREQ,
        )
    if opt_name == "kfac":
        return SaberKFAC(
            model,
            lr=KFAC_LR, damping=KFAC_DAMPING, update_freq=KFAC_UPDATE_FREQ,
            momentum=KFAC_MOMENTUM, weight_decay=KFAC_WEIGHT_DECAY,
            warmup_steps=KFAC_WARMUP_STEPS, enable_bose=False,
            max_full_factor_dim=KFAC_MAX_FULL_FACTOR_DIM,
            enable_diagnostics=True, diagnostics_interval=KFAC_UPDATE_FREQ,
        )
    if opt_name == "shampoo":
        from optims.shampoo import Shampoo
        return Shampoo(
            [p for p in model.parameters() if p.requires_grad],
            lr=SHAMPOO_LR, momentum=SHAMPOO_MOMENTUM, weight_decay=SHAMPOO_WEIGHT_DECAY,
            update_freq=SHAMPOO_UPDATE_FREQ, epsilon=SHAMPOO_EPSILON,
            max_full_factor_dim=SHAMPOO_MAX_FULL_FACTOR_DIM,
            enable_diagnostics=True, diagnostics_interval=SHAMPOO_UPDATE_FREQ,
        )
    raise ValueError(f"Unknown optimizer: {opt_name}")


# ==============================================================================
# TRAINING
# ==============================================================================


def run_training_for_optimizer(
    opt_name: str, model, processor, train_dataset, eval_data, device
) -> dict:
    print(f"\n{'=' * 60}")
    print(f"RUNNING OPTIMIZER: {opt_name}")
    print(f"{'=' * 60}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(MIXED_PRECISION)
    use_amp = amp_dtype is not None and device.type == "cuda"
    bf16 = MIXED_PRECISION == "bf16" and device.type == "cuda"
    fp16 = MIXED_PRECISION == "fp16" and device.type == "cuda"

    is_second_order = opt_name in {"saber", "kfac", "shampoo"}
    lr_map = {"adamw": ADAMW_LR, "sgd": SGD_LR, "saber": SABER_LR, "kfac": KFAC_LR, "shampoo": SHAMPOO_LR}
    wd_map = {"adamw": ADAMW_WEIGHT_DECAY, "sgd": SGD_WEIGHT_DECAY, "saber": SABER_WEIGHT_DECAY,
              "kfac": KFAC_WEIGHT_DECAY, "shampoo": SHAMPOO_WEIGHT_DECAY}

    warmup_steps_count = (
        0 if is_second_order
        else int(0.06 * (len(train_dataset) // (BATCH_SIZE * GRAD_ACCUM)) * EPOCHS)
    )

    out_dir = os.path.join(OUTPUT_DIR, opt_name)
    os.makedirs(out_dir, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=lr_map[opt_name],
        weight_decay=wd_map[opt_name],
        lr_scheduler_type="constant" if is_second_order else "cosine",
        warmup_steps=warmup_steps_count,
        logging_steps=LOG_INTERVAL,
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
        seed=SEED,
        bf16=bf16,
        fp16=fp16,
        dataloader_num_workers=NUM_WORKERS,
        dataloader_prefetch_factor=PREFETCH_FACTOR if NUM_WORKERS > 0 else None,
        dataloader_pin_memory=PIN_MEMORY and device.type == "cuda",
        dataloader_drop_last=True,
        gradient_checkpointing=False,
        remove_unused_columns=False,
    )

    opt = get_optimizer(opt_name, model)
    caption_cb = CaptionCallback(model, processor, eval_data, device, use_amp, amp_dtype)
    adapter_cb = AdapterCheckpointCallback(model, out_dir)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collate_fn,
        callbacks=[caption_cb, adapter_cb],
        optimizers=(opt, None),
    )

    t0 = time.time()
    train_out = trainer.train()
    total_time = time.time() - t0

    diag = aggregate_diagnostics(opt)
    final_bleu4 = caption_cb.bleu_scores[-1]["bleu4"] if caption_cb.bleu_scores else 0.0
    final_bleu1 = caption_cb.bleu_scores[-1]["bleu1"] if caption_cb.bleu_scores else 0.0
    return {
        "time": total_time,
        "peak_mem": caption_cb.peak_memory,
        "train_loss": getattr(train_out, "training_loss", None),
        "train_losses": caption_cb.train_losses,
        "bleu4": final_bleu4,
        "bleu1": final_bleu1,
        "bleu_scores": caption_cb.bleu_scores,
        "diagnostics": diag,
        "checkpoint_mid": os.path.join(out_dir, "checkpoint_mid"),
        "checkpoint_final": os.path.join(out_dir, "checkpoint_final"),
    }


# ==============================================================================
# MAIN
# ==============================================================================


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cuda.matmul.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print(f"Loading {DATASET_NAME}...")
    raw_train = load_dataset(DATASET_NAME, split="train")
    raw_val = load_dataset(DATASET_NAME, split="validation")
    if MAX_TRAIN_SAMPLES is not None:
        raw_train = raw_train.select(range(min(MAX_TRAIN_SAMPLES, len(raw_train))))
    if MAX_VAL_SAMPLES is not None:
        raw_val = raw_val.select(range(min(MAX_VAL_SAMPLES, len(raw_val))))
    print(f"Train images: {len(raw_train):,}  Val images: {len(raw_val):,}")

    print(f"Loading {MODEL_CHECKPOINT}...")
    processor = BlipProcessor.from_pretrained(MODEL_CHECKPOINT)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    train_dataset = Flickr30kCaptionDataset(raw_train, processor)
    eval_data = Flickr30kEvalData(raw_val)
    print(f"Train pairs: {len(train_dataset):,}  Val images: {len(eval_data.images):,}")

    results = {}
    for opt_name in OPTIMIZERS_TO_RUN:
        print(f"\n{'=' * 60}\n  Optimizer: {opt_name.upper()}\n{'=' * 60}")
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)

        bf16 = MIXED_PRECISION == "bf16" and device.type == "cuda"
        model = build_model(device, bf16)
        print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

        res = run_training_for_optimizer(opt_name, model, processor, train_dataset, eval_data, device)
        results[opt_name] = res

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- Final Report ---
    W = 125
    print("\n" + "=" * W)
    print(
        f"{'Optimizer':<12} | {'TrainLoss':<10} | {'BLEU-4':>7} | {'BLEU-1':>7} | "
        f"{'MaxLogDet':<10} | {'MeanKappa':<10} | {'Meank*':<8} | {'MeanReff':<10} | "
        f"{'PeakMem(MB)':<12} | {'Time(s)':<10}"
    )
    print("-" * W)
    for opt_name in OPTIMIZERS_TO_RUN:
        r = results[opt_name]
        d = r["diagnostics"]
        tl = f"{r['train_loss']:.4f}" if r["train_loss"] is not None else "n/a"
        pm = f"{r['peak_mem']:.1f}" if r["peak_mem"] > 0 else "n/a"
        print(
            f"{opt_name:<12} | {tl:<10} | {r['bleu4']:>6.1f}% | {r['bleu1']:>6.1f}% | "
            f"{d['max_logdet']:<10.2f} | {d['mean_kappa']:<10.2f} | "
            f"{d['mean_kstar']:<8.2f} | {d['mean_reff']:<10.2f} | "
            f"{pm:<12} | {r['time']:<10.1f}"
        )
    print("=" * W)

    print("\n--- Adapter Checkpoint Paths ---")
    for opt_name in OPTIMIZERS_TO_RUN:
        r = results[opt_name]
        print(
            f"  {opt_name:<12}  mid -> {r['checkpoint_mid']}"
            f"\n  {'':12}  end -> {r['checkpoint_final']}"
        )


if __name__ == "__main__":
    main()
