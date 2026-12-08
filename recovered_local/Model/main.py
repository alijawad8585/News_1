"""CLI for split preparation, DeBERTa training, test, and single prediction."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "Model" / "config.json"


def load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def predict(title, summary, max_length):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = ROOT / "Model_Result" / "best_model"
    if not model_dir.is_dir():
        raise FileNotFoundError("Train the model before predicting")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    inputs = tokenizer(title, summary, truncation=True, max_length=max_length,
                       return_tensors="pt")
    with torch.inference_mode():
        probabilities = torch.softmax(model(**inputs).logits, dim=-1)[0]
    label_id = int(torch.argmax(probabilities))
    return {"category": model.config.id2label[label_id], "category_id": label_id,
            "confidence": float(probabilities[label_id])}


def main():
    parser = argparse.ArgumentParser(description="News DeBERTa training phase")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("split", "train", "test"):
        commands.add_parser(command)
    predict_parser = commands.add_parser("predict")
    predict_parser.add_argument("--title", required=True)
    predict_parser.add_argument("--summary", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.command == "split":
        from Preprocessing.split import prepare_splits
        result = prepare_splits(config)
    elif args.command == "train":
        from .train import train
        result = {"best_model": str(train(config))}
    elif args.command == "test":
        from .test import test
        result = test(config)
    else:
        result = predict(args.title, args.summary, config["max_length"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
