"""Read prepared CSVs and tokenize title/summary pairs."""

import csv

from torch.utils.data import Dataset


class NewsDataset(Dataset):
    def __init__(self, csv_path, tokenizer, max_length):
        with open(csv_path, encoding="utf-8", newline="") as handle:
            self.rows = list(csv.DictReader(handle))
        if not self.rows:
            raise ValueError(f"Empty dataset: {csv_path}")
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        encoding = self.tokenizer(
            row["title"], row["summary"], truncation=True,
            max_length=self.max_length, padding="max_length", return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoding.items()}
        item["labels"] = int(row["label_id"])
        return item
