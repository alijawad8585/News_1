"""Evaluate the saved best model on the untouched test split."""

import csv
import json
from pathlib import Path

from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

from .dataset import NewsDataset
from .eval import save_test_report


ROOT = Path(__file__).resolve().parents[1]


def test(config):
    result_dir = ROOT / "Model_Result"
    best_dir = result_dir / "best_model"
    if not best_dir.is_dir():
        raise FileNotFoundError("Run 'python -m Model.main train' first")
    split_dir = ROOT / "Train-Test_Data"
    mapping = json.loads((split_dir / "summary.json").read_text(encoding="utf-8"))["label_mapping"]
    with (split_dir / "test.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    tokenizer = AutoTokenizer.from_pretrained(best_dir, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(best_dir)
    data = NewsDataset(split_dir / "test.csv", tokenizer, config["max_length"])
    args = TrainingArguments(output_dir=str(result_dir / "test_tmp"),
                             per_device_eval_batch_size=config["eval_batch_size"], report_to="none")
    prediction = Trainer(model=model, args=args).predict(data)
    metrics = save_test_report(prediction, rows, mapping, result_dir)
    (result_dir / "test.log").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
