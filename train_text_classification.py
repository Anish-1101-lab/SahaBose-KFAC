import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import BertModel, BertTokenizer, RobertaModel, RobertaTokenizer

from saber.optimizer import SaberKFAC


class TextClassifier(nn.Module):
    def __init__(self, model_name, num_classes=2):
        super().__init__()
        if model_name == "bert":
            self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
            self.encoder = BertModel.from_pretrained("bert-base-uncased")
            hidden_size = 768
        elif model_name == "roberta":
            self.tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
            self.encoder = RobertaModel.from_pretrained("roberta-base")
            hidden_size = 768
        else:
            raise ValueError(f"Model {model_name} not supported")
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids, attention_mask) -> torch.Tensor:
        outputs = self.encoder(input_ids, attention_mask=attention_mask)
        pooled = outputs[1]  # [CLS] pooled output
        return self.classifier(pooled)


class SST2Dataset(Dataset):
    def __init__(self, hf_dataset, tokenizer, max_length=128, max_samples=None):
        self.data = hf_dataset if max_samples is None else hf_dataset.select(range(min(max_samples, len(hf_dataset))))
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        encoding = self.tokenizer(
            item["sentence"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(item["label"], dtype=torch.long),
        }


def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            logits = model(input_ids, attention_mask)
            total_loss += F.cross_entropy(logits, labels).item()
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            total += labels.size(0)
    model.train()
    return total_loss / len(loader), 100.0 * correct / total


def train():
    seed = 1
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = TextClassifier("bert", num_classes=2)
    model.to(device)

    raw = load_dataset("glue", "sst2")
    max_samples = 100  # set to e.g. 1000 to cap dataset size for quick runs
    train_ds = SST2Dataset(raw["train"], model.tokenizer, max_samples=max_samples)
    val_ds = SST2Dataset(raw["validation"], model.tokenizer, max_samples=max_samples)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    optimizer = SaberKFAC(model, lr=1e-3, update_freq=10)

    start_time = time.time()
    model.train()
    for epoch in range(1, 3):
        total_loss = 0.0
        correct = 0
        total = 0

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()

            correct += (logits.argmax(dim=-1) == labels).sum().item()
            total += labels.size(0)
            total_loss += loss.item()

            if step % 50 == 0:
                elapsed = time.time() - start_time
                print(
                    f"Epoch {epoch} | Step {step:4d} | Loss {loss.item():.4f} | "
                    f"Acc {100.0 * correct / total:.2f}% | Time {elapsed:.1f}s"
                )

        val_loss, val_acc = evaluate(model, val_loader, device)
        print(f"Epoch {epoch} complete | Val Loss {val_loss:.4f} | Val Acc {val_acc:.2f}%")

    print(f"Training complete in {time.time() - start_time:.1f}s")


if __name__ == "__main__":
    train()
