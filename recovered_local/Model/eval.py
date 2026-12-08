"""Common classification metrics and held-out error reports."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)


def compute_metrics(prediction):
    predictions = np.argmax(prediction.predictions, axis=1)
    truth = prediction.label_ids
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predictions, average="macro", zero_division=0,
    )
    return {"accuracy": accuracy_score(truth, predictions),
            "precision_macro": precision, "recall_macro": recall, "f1_macro": f1}


def save_test_report(prediction, rows, mapping, output_dir):
    output_dir = Path(output_dir)
    labels = sorted(int(key) for key in mapping)
    names = [mapping[str(index)]["name"] for index in labels]
    logits = np.asarray(prediction.predictions)
    predicted = np.argmax(logits, axis=1)
    truth = np.asarray(prediction.label_ids)
    shifted = logits - logits.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    report = classification_report(truth, predicted, labels=labels, target_names=names,
                                   zero_division=0)
    matrix = confusion_matrix(truth, predicted, labels=labels)
    (output_dir / "test_report.txt").write_text(report, encoding="utf-8")
    (output_dir / "confusion_matrix.json").write_text(json.dumps(
        {"labels": names, "matrix": matrix.tolist()}, indent=2), encoding="utf-8")
    with (output_dir / "test_errors.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["source_row", "title", "true_label", "predicted_label", "confidence"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(rows):
            if truth[index] != predicted[index]:
                writer.writerow({"source_row": row["source_row"], "title": row["title"],
                                 "true_label": names[int(truth[index])],
                                 "predicted_label": names[int(predicted[index])],
                                 "confidence": round(float(probabilities[index, predicted[index]]), 5)})
    pairs = Counter((names[int(a)], names[int(b)]) for a, b in zip(truth, predicted) if a != b)
    metrics = compute_metrics(prediction)
    (output_dir / "test_metrics.json").write_text(json.dumps(
        {**metrics, "samples": len(rows), "top_confusions": [
            {"true": a, "predicted": b, "count": count}
            for (a, b), count in pairs.most_common(20)]}, indent=2), encoding="utf-8")
    return metrics
