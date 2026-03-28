"""
QA Fine-tuning: LLaMA 3.1-8B-Instruct on SQuAD
================================================
Fine-tunes LLaMA on SQuAD formatted as causal LM with answer-only loss.
Supports LoRA and full fine-tuning. Runs AdamW and SABER side by side.

Answer-only loss
----------------
The input sequence is:
    "Context: {context}\nQuestion: {question}\nAnswer: {answer}"

We only supervise on the answer tokens. All context + question tokens get
label = -100 so the cross-entropy loss ignores them. This prevents the model
from wasting gradient signal trying to predict the prompt.

Implementation:
    1. Tokenize the prefix ("Context: ...\nQuestion: ...\nAnswer: ")
       separately to find its length in tokens.
    2. Set labels[:prefix_len] = -100 for each sample.
    3. The model only backprops through the answer span.

Metrics tracked
---------------
  Training:
    - answer_loss      cross-entropy on answer tokens only (primary signal)
    - grad_norm        global gradient norm after clipping; useful for
                       comparing SABER vs AdamW update magnitudes
  Validation (per epoch):
    - val_loss         cross-entropy on answer tokens (same masking)
    - val_ppl          exp(val_loss) -- perplexity on answer span
    - exact_match (EM) fraction of predictions that match the gold answer
                       exactly after normalisation (lower-case, strip punct)
    - f1               mean token-level F1 between predicted and gold answer
                       (same normalisation as EM); standard SQuAD metric

Requires: torch, transformers, datasets, peft, matplotlib
    pip install transformers datasets peft matplotlib
"""

import json
import os
import re
import string
import time
from collections import Counter

import torch
import torch.nn as nn
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from profiler_toolbox import create_profiler_session, should_profile_optimizer
from run_utils import prepare_run_dir
from train_script_utils import parse_runtime_args_with_profiler, plot_two_panel_metrics

# ═══════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════

OPTIMIZERS_TO_RUN = ["adamw"]

MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"

USE_LORA               = True
LORA_RANK              = 16
LORA_ALPHA             = 32.0
LORA_TARGET_MODULES    = ["q_proj", "v_proj"]
GRADIENT_CHECKPOINTING = True

DATASET_SIZE      = 10000
MAX_LENGTH        = 256
EVAL_SPLIT_RATIO  = 0.05

EPOCHS         = 1
BATCH_SIZE     = 4
EVAL_BATCH_SIZE = 8
GRAD_ACCUM     = 4
MIXED_PRECISION = "bf16"
LOG_INTERVAL   = 10

# Max new tokens to generate during validation for EM/F1 scoring.
# Keep small to avoid slow eval; answer spans are typically < 20 tokens.
MAX_NEW_TOKENS_EVAL = 32

NUM_WORKERS     = min(4, os.cpu_count() or 1)
PREFETCH_FACTOR = 2
PIN_MEMORY      = True

ADAMW_LR           = 2e-5
ADAMW_WEIGHT_DECAY = 0.01

SABER_LR                  = 1e-5
SABER_DAMPING             = 0.1
SABER_UPDATE_FREQ         = 50
SABER_MOMENTUM            = 0.9
SABER_WEIGHT_DECAY        = 0.01
SABER_WARMUP_STEPS        = 200
SABER_MAX_FULL_FACTOR_DIM = 1024
SABER_ENABLE_BOSE         = True

KFAC_LR                  = 1e-4
KFAC_DAMPING             = 0.1
KFAC_UPDATE_FREQ         = 50
KFAC_MOMENTUM            = 0.9
KFAC_WEIGHT_DECAY        = 0.01
KFAC_WARMUP_STEPS        = 200
KFAC_MAX_FULL_FACTOR_DIM = 2048

SEED         = 1
DEVICE       = "auto"
SAVE_PLOT    = "qa_optimizer_comparison.png"
SAVE_METRICS = "qa_metrics.json"

OPTIMIZER_COLORS = {
    "adamw": "#3498DB",
    "kfac":  "#F39C12",
    "saber": "#2ECC71",
}


# ═══════════════════════════════════════════════════════════════════════════
# SQuAD METRICS  (EM + F1)
# ═══════════════════════════════════════════════════════════════════════════

def _normalize_answer(s: str) -> str:
    """
    Normalise an answer string for SQuAD-style EM/F1 comparison.

    Steps (matching the official SQuAD evaluation script):
        1. Lower-case
        2. Remove punctuation
        3. Remove articles ("a", "an", "the")
        4. Collapse whitespace

    Args:
        s: raw answer string
    Returns:
        normalised string
    """
    s = s.lower()
    s = s.translate(str.maketrans("", "", string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = " ".join(s.split())
    return s


def _squad_exact_match(pred: str, gold: str) -> float:
    """
    Returns 1.0 if pred == gold after normalisation, else 0.0.

    Args:
        pred: model-generated answer string
        gold: ground-truth answer string
    Returns:
        float in {0.0, 1.0}
    """
    return float(_normalize_answer(pred) == _normalize_answer(gold))


def _squad_f1(pred: str, gold: str) -> float:
    """
    Token-level F1 between predicted and gold answer (SQuAD standard metric).

    Formula:
        precision = |common_tokens| / |pred_tokens|
        recall    = |common_tokens| / |gold_tokens|
        F1        = 2 * precision * recall / (precision + recall)

    where common_tokens is the multiset intersection of pred and gold token bags.

    Both strings are normalised before tokenisation (split on whitespace).

    Edge case: if either string is empty after normalisation, returns 0.0.

    Args:
        pred: model-generated answer string
        gold: ground-truth answer string
    Returns:
        float in [0.0, 1.0]
    """
    pred_tokens = _normalize_answer(pred).split()
    gold_tokens = _normalize_answer(gold).split()

    if not pred_tokens or not gold_tokens:
        return 0.0

    # Multiset intersection: count min occurrences of each token
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_common = sum(common.values())

    if num_common == 0:
        return 0.0

    precision = num_common / len(pred_tokens)
    recall    = num_common / len(gold_tokens)
    f1        = 2 * precision * recall / (precision + recall)
    return f1


# ═══════════════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════════════

# Separator between question prompt and answer; used to locate the answer
# span start when computing prefix length for label masking.
ANSWER_SEP = "\nAnswer: "


def _build_prefix(context: str, question: str) -> str:
    """Returns the prompt prefix that precedes the answer tokens."""
    return f"Context: {context}\nQuestion: {question}{ANSWER_SEP}"


def _build_full_text(context: str, question: str, answer: str) -> str:
    """Returns the full training sequence: prefix + answer."""
    return _build_prefix(context, question) + answer


class SQuADCLMDataset(Dataset):
    """
    Formats SQuAD as causal LM with answer-only supervision.

    Each sample is tokenised as:
        "Context: {context}\nQuestion: {question}\nAnswer: {answer}"

    Labels are set to -100 for all prefix (context + question) tokens,
    so the cross-entropy loss only backpropagates through the answer span.

    This is strictly better than full-sequence supervision for extractive QA:
    the model doesn't waste capacity predicting the prompt it was given.

    Label masking strategy:
        1. Tokenise the prefix alone (without answer) to get prefix_len.
        2. Set labels[:prefix_len] = -100.
        3. Also mask padding tokens (attention_mask == 0) -> -100.

    Assumption: the tokeniser is the same for prefix and full text (i.e. no
    special BOS/EOS difference between tokenising substrings vs full strings).
    We use add_special_tokens=False for the prefix to avoid double-counting
    any BOS token that the full-text tokenisation adds.
    """

    def __init__(self, hf_dataset, tokenizer, max_length: int):
        self.tokenizer  = tokenizer
        self.max_length = max_length
        self.samples: list[dict] = []

        for item in hf_dataset:
            context  = item["context"][:500]
            question = item["question"]
            answer   = item["answers"]["text"][0] if item["answers"]["text"] else ""
            self.samples.append({
                "context":  context,
                "question": question,
                "answer":   answer,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s        = self.samples[idx]
        context  = s["context"]
        question = s["question"]
        answer   = s["answer"]

        full_text = _build_full_text(context, question, answer)
        prefix    = _build_prefix(context, question)

        # Tokenise full sequence (with padding + truncation)
        full_enc = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids      = full_enc["input_ids"].squeeze(0)       # (L,)
        attention_mask = full_enc["attention_mask"].squeeze(0)  # (L,)

        # Tokenise prefix alone to find how many tokens to mask.
        # add_special_tokens=False avoids prepending BOS again if the full
        # tokenisation already includes it, preventing an off-by-one error.
        prefix_enc = self.tokenizer(
            prefix,
            add_special_tokens=False,
            return_tensors="pt",
        )
        prefix_len = prefix_enc["input_ids"].shape[1]

        # Build labels: clone input_ids, then mask prefix + padding
        labels = input_ids.clone()
        labels[:prefix_len]              = -100   # mask the prompt
        labels[attention_mask == 0]      = -100   # mask padding

        return {
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "labels":         labels,
            "answer":         answer,   # kept as str for EM/F1 at eval time
            "prefix":         prefix,  # kept as str for generation at eval time
        }


def collate_fn(batch: list[dict]) -> dict:
    """
    Collates a batch of SQuAD samples.

    Tensor fields (input_ids, attention_mask, labels) are stacked normally.
    String fields (answer, prefix) are kept as plain Python lists because
    torch.stack doesn't handle strings -- they're used directly during eval.
    """
    tensor_keys = ["input_ids", "attention_mask", "labels"]
    string_keys = ["answer", "prefix"]
    out = {k: torch.stack([item[k] for item in batch]) for k in tensor_keys}
    for k in string_keys:
        out[k] = [item[k] for item in batch]
    return out


# ═══════════════════════════════════════════════════════════════════════════
# MODEL + LORA
# ═══════════════════════════════════════════════════════════════════════════

def load_tokenizer():
    print(f"Loading tokenizer: {MODEL_NAME}")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model_and_tokenizer(device, tokenizer=None):
    if tokenizer is None:
        print(f"Loading tokenizer and model: {MODEL_NAME}")
        tokenizer = load_tokenizer()
    else:
        print(f"Loading model: {MODEL_NAME}")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16 if MIXED_PRECISION == "bf16" else torch.float32,
    )
    if GRADIENT_CHECKPOINTING:
        model.gradient_checkpointing_enable()

    model = model.to(device)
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
    total     = sum(p.numel() for p in model.parameters())
    print(
        f"LoRA applied (rank={LORA_RANK}, alpha={LORA_ALPHA}) | "
        f"Trainable: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)"
    )
    return model


# ═══════════════════════════════════════════════════════════════════════════
# OPTIMIZER FACTORY
# ═══════════════════════════════════════════════════════════════════════════

def validate_saber_coverage(model):
    """
    Checks all trainable params are covered by SABER's module registry.
    With lora_only=True this is only LoRA Linear layers, so it always passes
    cleanly -- kept here for full fine-tuning safety.
    """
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
        n for n, p in model.named_parameters()
        if p.requires_grad and id(p) not in supported
    ]
    if uncovered:
        preview = ", ".join(uncovered[:8])
        if len(uncovered) > 8:
            preview += f", ... (+{len(uncovered) - 8} more)"
        raise ValueError(
            f"Unsupported trainable params ({len(uncovered)}): {preview}"
        )


def build_optimizer(model, opt_name: str):
    if opt_name == "adamw":
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=ADAMW_LR, weight_decay=ADAMW_WEIGHT_DECAY,
        )
        hp = {"lr": ADAMW_LR, "weight_decay": ADAMW_WEIGHT_DECAY}
        return opt, hp

    from saber_optim_loader import load_saber_kfac
    SaberKFAC = load_saber_kfac()

    if opt_name == "saber":
        validate_saber_coverage(model)
        opt = SaberKFAC(
            model, lr=SABER_LR, damping=SABER_DAMPING,
            update_freq=SABER_UPDATE_FREQ, momentum=SABER_MOMENTUM,
            weight_decay=SABER_WEIGHT_DECAY, warmup_steps=SABER_WARMUP_STEPS,
            enable_bose=SABER_ENABLE_BOSE,
            max_full_factor_dim=SABER_MAX_FULL_FACTOR_DIM,
            trainable_only=True, lora_only=True,
        )
        hp = {
            "lr": SABER_LR, "damping": SABER_DAMPING,
            "update_freq": SABER_UPDATE_FREQ, "momentum": SABER_MOMENTUM,
            "weight_decay": SABER_WEIGHT_DECAY, "warmup_steps": SABER_WARMUP_STEPS,
            "enable_bose": SABER_ENABLE_BOSE,
        }
        return opt, hp

    if opt_name == "kfac":
        validate_saber_coverage(model)
        opt = SaberKFAC(
            model, lr=KFAC_LR, damping=KFAC_DAMPING,
            update_freq=KFAC_UPDATE_FREQ, momentum=KFAC_MOMENTUM,
            weight_decay=KFAC_WEIGHT_DECAY, warmup_steps=KFAC_WARMUP_STEPS,
            enable_bose=False,
            max_full_factor_dim=KFAC_MAX_FULL_FACTOR_DIM,
            trainable_only=True, lora_only=True,
        )
        hp = {
            "lr": KFAC_LR, "damping": KFAC_DAMPING,
            "update_freq": KFAC_UPDATE_FREQ, "momentum": KFAC_MOMENTUM,
            "weight_decay": KFAC_WEIGHT_DECAY, "warmup_steps": KFAC_WARMUP_STEPS,
            "enable_bose": False,
        }
        return opt, hp

    raise ValueError(f"Unknown optimizer: {opt_name}")


# ═══════════════════════════════════════════════════════════════════════════
# GRAD NORM UTILITY
# ═══════════════════════════════════════════════════════════════════════════

def compute_grad_norm(model) -> float:
    """
    Computes the global L2 gradient norm across all trainable parameters.

    Formula:
        grad_norm = sqrt( sum_{p in params} ||grad_p||_F^2 )

    This is the same quantity that torch.nn.utils.clip_grad_norm_ computes
    internally before clipping. Tracking it lets you:
      - Detect exploding/vanishing gradients early
      - Compare how SABER vs AdamW scale the raw gradient signal
        (SABER's preconditioner typically reduces effective grad norm)
      - Correlate spikes with loss instabilities

    Assumption: called after loss.backward() and before optimizer.step(),
    so .grad is populated. Parameters with .grad = None are skipped.

    Args:
        model: nn.Module (or PEFT-wrapped model)
    Returns:
        float: global gradient L2 norm (0.0 if no grads found)
    """
    total_sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_sq += p.grad.detach().float().norm(2).item() ** 2
    return total_sq ** 0.5


# ═══════════════════════════════════════════════════════════════════════════
# EVALUATION  (loss + PPL + EM + F1)
# ═══════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate(model, tokenizer, loader, device, use_amp, amp_dtype, profiler) -> dict:
    """
    Runs validation and returns a dict of metrics:

        val_loss    -- answer-only cross-entropy (same masking as training)
        val_ppl     -- exp(val_loss)
        exact_match -- fraction of greedy-decoded answers that exactly match
                       the gold answer after normalisation (0-100 %)
        f1          -- mean token-level F1 between decoded and gold answers
                       (0-100 %)

    Generation strategy for EM/F1:
        - Feed the prefix (context + question + "Answer: ") as input_ids
        - Greedily decode up to MAX_NEW_TOKENS_EVAL tokens
        - Strip the prefix from the generated output to get the answer span
        - Compare to the gold answer string

    Note: greedy decoding is used (not beam search) to keep eval fast.
    For a more thorough eval, replace with model.generate(..., num_beams=4).

    Assumption: the batch collator includes "prefix" (list of str) and
    "answer" (list of str) alongside the tensor fields.

    Args:
        model:     the (possibly PEFT-wrapped) causal LM
        tokenizer: matching tokenizer
        loader:    validation DataLoader
        device:    torch.device
        use_amp:   bool
        amp_dtype: torch.dtype or None
        profiler:  profiler context manager
    Returns:
        dict with keys: val_loss, val_ppl, exact_match, f1
    """
    model.eval()
    total_loss, total_tokens = 0.0, 0
    em_scores, f1_scores = [], []

    for batch in loader:
        input_ids      = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels         = batch["labels"].to(device, non_blocking=True)
        gold_answers   = batch["answer"]   # list[str]
        prefixes       = batch["prefix"]   # list[str]

        # ── Answer-only loss (same masking as training) ──────────────────
        with profiler.phase("eval_step"):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )

        n_tokens = (labels != -100).sum().item()
        total_loss   += outputs.loss.item() * n_tokens
        total_tokens += n_tokens

        # ── EM / F1: generate answer from prefix only ────────────────────
        for prefix_str, gold in zip(prefixes, gold_answers):
            prefix_enc = tokenizer(
                prefix_str,
                return_tensors="pt",
                truncation=True,
                max_length=MAX_LENGTH,
            )
            prefix_ids  = prefix_enc["input_ids"].to(device)
            prefix_mask = prefix_enc["attention_mask"].to(device)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                gen_ids = model.generate(
                    input_ids=prefix_ids,
                    attention_mask=prefix_mask,
                    max_new_tokens=MAX_NEW_TOKENS_EVAL,
                    do_sample=False,          # greedy
                    pad_token_id=tokenizer.eos_token_id,
                )

            # Decode only the newly generated tokens (strip the prefix)
            new_tokens = gen_ids[0, prefix_ids.shape[1]:]
            pred = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

            em_scores.append(_squad_exact_match(pred, gold))
            f1_scores.append(_squad_f1(pred, gold))

    avg_loss = total_loss / max(total_tokens, 1)
    avg_ppl  = min(torch.exp(torch.tensor(avg_loss)).item(), 1e6)
    avg_em   = 100.0 * (sum(em_scores) / len(em_scores) if em_scores else 0.0)
    avg_f1   = 100.0 * (sum(f1_scores) / len(f1_scores) if f1_scores else 0.0)

    model.train()
    return {
        "val_loss":    avg_loss,
        "val_ppl":     avg_ppl,
        "exact_match": avg_em,
        "f1":          avg_f1,
    }


# ═══════════════════════════════════════════════════════════════════════════
# TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════════════

def run_training(model, tokenizer, train_loader, val_loader, optimizer, device, profiler) -> dict:
    """
    Trains with answer-only cross-entropy loss + gradient accumulation.

    Tracked per LOG_INTERVAL optimizer steps:
        train_losses  -- answer-only CE loss (averaged over accum window)
        grad_norms    -- global L2 grad norm (after backward, before step)
        step_times    -- wall-clock seconds since training start

    Tracked per epoch:
        val_losses    -- answer-only CE loss on validation set
        val_ppls      -- perplexity on validation set
        exact_matches -- EM % on validation set
        f1_scores     -- F1 % on validation set
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)
    start = time.time()

    amp_dtype  = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(MIXED_PRECISION)
    use_amp    = amp_dtype is not None and device.type == "cuda"
    use_scaler = use_amp and amp_dtype == torch.float16
    scaler     = torch.amp.GradScaler("cuda", enabled=use_scaler)

    train_losses:  list[float] = []
    grad_norms:    list[float] = []
    val_losses:    list[float] = []
    val_ppls:      list[float] = []
    exact_matches: list[float] = []
    f1_scores:     list[float] = []
    step_times:    list[float] = []

    global_step = 0
    accum_loss  = 0.0
    accum_gnorm = 0.0   # accumulate grad norms over the log window

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()

        for accum_step, batch in enumerate(train_loader):
            input_ids      = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels         = batch["labels"].to(device, non_blocking=True)

            # Forward -- labels already have prefix masked to -100
            with profiler.phase("forward"):
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )
                    loss = outputs.loss / GRAD_ACCUM

            with profiler.phase("backward"):
                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

            accum_loss += loss.item()

            # Measure grad norm after backward, before the optimizer touches grads
            accum_gnorm += compute_grad_norm(model)

            if (accum_step + 1) % GRAD_ACCUM == 0:
                with profiler.phase("optimizer_step"):
                    if use_scaler:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                profiler.on_optimizer_step()

                with profiler.phase("zero_grad"):
                    optimizer.zero_grad(set_to_none=True)

                global_step += 1

                if global_step % LOG_INTERVAL == 0:
                    elapsed  = time.time() - start
                    avg_loss = accum_loss / LOG_INTERVAL   # already divided by GRAD_ACCUM above
                    avg_gn   = accum_gnorm / (LOG_INTERVAL * GRAD_ACCUM)
                    ppl      = min(torch.exp(torch.tensor(avg_loss)).item(), 1e6)
                    print(
                        f"Epoch {epoch} | Step {global_step:5d} | "
                        f"AnswerLoss {avg_loss:.4f} | PPL {ppl:.1f} | "
                        f"GradNorm {avg_gn:.3f} | Time {elapsed:.1f}s"
                    )
                    train_losses.append(avg_loss)
                    grad_norms.append(avg_gn)
                    step_times.append(elapsed)
                    accum_loss  = 0.0
                    accum_gnorm = 0.0

        # Flush leftover grads if dataset doesn't divide evenly by GRAD_ACCUM
        if len(train_loader) % GRAD_ACCUM != 0:
            with profiler.phase("optimizer_step"):
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
            profiler.on_optimizer_step()
            with profiler.phase("zero_grad"):
                optimizer.zero_grad(set_to_none=True)

        epoch_time = time.time() - epoch_start

        vm = evaluate(model, tokenizer, val_loader, device, use_amp, amp_dtype, profiler)
        val_losses.append(vm["val_loss"])
        val_ppls.append(vm["val_ppl"])
        exact_matches.append(vm["exact_match"])
        f1_scores.append(vm["f1"])

        print(
            f"Epoch {epoch} done ({epoch_time:.1f}s) | "
            f"ValLoss {vm['val_loss']:.4f} | ValPPL {vm['val_ppl']:.1f} | "
            f"EM {vm['exact_match']:.1f}% | F1 {vm['f1']:.1f}%"
        )

    total_time = time.time() - start
    return {
        "train_losses":  train_losses,
        "grad_norms":    grad_norms,
        "val_losses":    val_losses,
        "val_ppls":      val_ppls,
        "exact_matches": exact_matches,
        "f1_scores":     f1_scores,
        "step_times":    step_times,
        "total_time":    total_time,
        # Convenience finals for the summary table
        "final_val_loss":    val_losses[-1]    if val_losses    else 0.0,
        "final_val_ppl":     val_ppls[-1]      if val_ppls      else 0.0,
        "final_exact_match": exact_matches[-1] if exact_matches else 0.0,
        "final_f1":          f1_scores[-1]     if f1_scores     else 0.0,
    }


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    args    = parse_runtime_args_with_profiler("QA model training")
    run_dir = prepare_run_dir("qa")
    print(f"Run directory: {run_dir}")

    global SAVE_PLOT, SAVE_METRICS
    SAVE_PLOT    = str(run_dir / "qa_optimizer_comparison.png")
    SAVE_METRICS = str(run_dir / "qa_metrics.json")

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cuda.matmul.allow_tf32 = True

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if DEVICE == "auto" else torch.device(DEVICE)
    )
    print(f"Device: {device}")

    print("Loading SQuAD...")
    raw = load_dataset("squad", split="train")
    raw = raw.select(range(min(DATASET_SIZE, len(raw))))
    split     = raw.train_test_split(test_size=EVAL_SPLIT_RATIO, seed=SEED)
    raw_train = split["train"]
    raw_val   = split["test"]
    print(f"Train: {len(raw_train):,}  Val: {len(raw_val):,}")

    tokenizer     = load_tokenizer()
    train_dataset = SQuADCLMDataset(raw_train, tokenizer, MAX_LENGTH)
    val_dataset   = SQuADCLMDataset(raw_val,   tokenizer, MAX_LENGTH)

    loader_kw = dict(
        collate_fn=collate_fn,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY and device.type == "cuda",
    )
    if NUM_WORKERS > 0:
        loader_kw["prefetch_factor"] = PREFETCH_FACTOR

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE,
        shuffle=True, drop_last=True, **loader_kw,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=EVAL_BATCH_SIZE,
        shuffle=False, **loader_kw,
    )

    results = {}
    for opt_name in OPTIMIZERS_TO_RUN:
        print(f"\n{'=' * 60}")
        print(f"  Optimizer: {opt_name.upper()}")
        print(f"{'=' * 60}")

        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)

        model, _ = load_model_and_tokenizer(device, tokenizer=tokenizer)
        if USE_LORA:
            model = apply_lora(model)

        optimizer, hp = build_optimizer(model, opt_name)
        print("\n  Hyperparams:")
        for k, v in sorted(hp.items()):
            print(f"    {k}: {v}")
        print()

        profile_this = (
            args.enable_profiler
            and should_profile_optimizer(opt_name, args.profile_optimizer_names)
        )
        profiler = create_profiler_session(
            enabled=profile_this, device=device,
            run_dir=run_dir, label=opt_name,
            config_path=args.profiler_config,
        )
        profiler.attach_optimizer(optimizer)

        metrics = run_training(
            model, tokenizer, train_loader, val_loader, optimizer, device, profiler,
        )
        profiler.finalize()
        results[opt_name] = metrics

        print(
            f"\n[{opt_name}] "
            f"ValLoss {metrics['final_val_loss']:.4f} | "
            f"ValPPL {metrics['final_val_ppl']:.1f} | "
            f"EM {metrics['final_exact_match']:.1f}% | "
            f"F1 {metrics['final_f1']:.1f}% | "
            f"Time {metrics['total_time']:.1f}s"
        )

        del model, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ── Summary table ──────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print(f"  {'Opt':<10} {'ValLoss':>9} {'ValPPL':>9} {'EM%':>7} {'F1%':>7} {'Time':>9}")
    print(f"  {'-'*10} {'-'*9} {'-'*9} {'-'*7} {'-'*7} {'-'*9}")
    for name, m in results.items():
        print(
            f"  {name:<10} "
            f"{m['final_val_loss']:>9.4f} "
            f"{m['final_val_ppl']:>9.1f} "
            f"{m['final_exact_match']:>6.1f}% "
            f"{m['final_f1']:>6.1f}% "
            f"{m['total_time']:>8.1f}s"
        )
    print(f"{'=' * 70}")

    model_label = MODEL_NAME.split("/")[-1]
    lora_label  = f"LoRA r={LORA_RANK}" if USE_LORA else "Full Fine-tune"
    plot_two_panel_metrics(
        results,
        save_plot=SAVE_PLOT,
        suptitle=f"SQuAD QA: {model_label} ({lora_label})",
        left_metric="train_losses",
        left_title="Training Loss (Answer-Only)",
        left_xlabel="Optimizer Step",
        left_ylabel="Cross-Entropy Loss",
        right_metric="val_losses",
        right_title="Validation Loss (Answer-Only)",
        right_xlabel="Epoch",
        right_ylabel="Cross-Entropy Loss",
        optimizer_colors=OPTIMIZER_COLORS,
    )

    with open(SAVE_METRICS, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Metrics saved -> {SAVE_METRICS}")


if __name__ == "__main__":
    main()