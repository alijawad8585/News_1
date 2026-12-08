"""Fine-tune DeBERTa on train and validation data only."""

import json
from pathlib import Path

import torch
from transformers import (DataCollatorWithPadding, EarlyStoppingCallback,
                          Trainer, TrainingArguments, set_seed)

from .dataset import NewsDataset
from .eval import compute_metrics
from .model import build_model


ROOT = Path(__file__).resolve().parents[1]


def train(config):
    split_dir = ROOT / "Train-Test_Data"
    summary_path = split_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError("Run 'python -m Model.main split' first")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    mapping = summary["label_mapping"]
    set_seed(config["seed"])
    model, tokenizer = build_model(config["model_name"], mapping)
    train_data = NewsDataset(split_dir / "train.csv", tokenizer, config["max_length"])
    val_data = NewsDataset(split_dir / "val.csv", tokenizer, config["max_length"])
    result_dir = ROOT / "Model_Result"
    checkpoint_dir = result_dir / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["train_batch_size"],
        per_device_eval_batch_size=config["eval_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"], weight_decay=config["weight_decay"],
        warmup_ratio=config["warmup_ratio"],
        eval_strategy="epoch", save_strategy="epoch", logging_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="f1_macro",
        greater_is_better=True, save_total_limit=config["save_total_limit"],
        fp16=torch.cuda.is_available(), report_to="none", seed=config["seed"],
    )
    trainer = Trainer(
        model=model, args=args, train_dataset=train_data, eval_dataset=val_data,
        processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=config["early_stopping_patience"])],
    )
    outcome = trainer.train()
    best_dir = result_dir / "best_model"
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))
    (result_dir / "label_mapping.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    (result_dir / "train.log").write_text(json.dumps({
        "training_metrics": outcome.metrics,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_validation_metric": trainer.state.best_metric,
        "history": trainer.state.log_history,
    }, indent=2), encoding="utf-8")
    return best_dir
