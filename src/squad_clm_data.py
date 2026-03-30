"""Shared SQuAD → causal LM preprocessing for Trainer + DataCollatorForLanguageModeling."""

# Truncate raw context string before formatting (matches prior train_gemma / train_squad scripts).
CONTEXT_CHAR_LIMIT = 200


def format_squad_for_clm(examples, tokenizer, max_length: int = 128):
    """Batched map fn: one CLM example per row, full-sequence next-token loss via HF collator."""
    texts = []
    for ctx, q, a in zip(
        examples["context"], examples["question"], examples["answers"]
    ):
        ans = a["text"][0] if len(a["text"]) > 0 else "Unknown"
        text = (
            f"Context: {ctx[:CONTEXT_CHAR_LIMIT]}\nQuestion: {q}\nAnswer: {ans}"
        )
        texts.append(text)

    return tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding=False,
    )
