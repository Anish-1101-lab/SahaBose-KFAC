def compute_accuracy(model, eval_dataloader, tokenizer, device, label_words):
    model.eval()
    correct = 0
    total = 0

    label_token_ids = get_label_token_ids(tokenizer, label_words)
    
    # Sanity check: count how many samples match each label token
    from collections import Counter
    target_dist = Counter()
    pred_dist = Counter()

    with torch.no_grad():
        for batch in eval_dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits

            for i in range(input_ids.shape[0]):
                mask = labels[i] != -100
                if not mask.any():
                    continue

                valid_indices = torch.where(mask)[0]

                for idx in valid_indices:
                    idx = idx.item()
                    tok = labels[i, idx].item()

                    if tok in label_token_ids:
                        pred_logits = logits[i, idx - 1, :]
                        relevant_logits = pred_logits[label_token_ids]
                        pred_label_idx = torch.argmax(relevant_logits).item()
                        target_label_idx = label_token_ids.index(tok)

                        target_dist[label_words[target_label_idx]] += 1
                        pred_dist[label_words[pred_label_idx]] += 1

                        if pred_label_idx == target_label_idx:
                            correct += 1
                        total += 1
                        break

    print(f"[DIAG] Total matched samples: {total} / 1000")
    print(f"[DIAG] Target label distribution: {dict(target_dist)}")
    print(f"[DIAG] Predicted label distribution: {dict(pred_dist)}")

    accuracy = correct / total if total > 0 else 0.0
    return accuracy