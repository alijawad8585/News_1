"""Resume-safe, local, content-grounded article summarization.

Writes a new CSV; it never changes the source dataset.  Long articles are
summarized in chunks and the chunk summaries are combined.  Every output row
retains the source fields and adds summary metadata.
"""

import argparse
import csv
import json
import os
import re
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


csv.field_size_limit(2_147_483_647)
MODEL_NAME = "facebook/bart-large-cnn"
SUMMARY_COLUMNS = ["summary", "summary_method", "summary_quality_status"]


def normalize(text):
    return re.sub(r"\s+", " ", (text or "")).strip()


def chunks(text, max_chars=3000):
    """Split at word boundaries so every part is within BART's context."""
    words = normalize(text).split()
    current, parts = [], []
    size = 0
    for word in words:
        if current and size + len(word) + 1 > max_chars:
            parts.append(" ".join(current))
            current, size = [], 0
        current.append(word)
        size += len(word) + 1
    if current:
        parts.append(" ".join(current))
    return parts or [""]


class LocalSummarizer:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(self.device)
        self.model.eval()

    def one_summary(self, text, min_length=35, max_length=110):
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=1024,
            truncation=True,
        ).to(self.device)
        with torch.inference_mode():
            output = self.model.generate(
                **encoded,
                num_beams=4,
                do_sample=False,
                min_length=min_length,
                max_length=max_length,
                no_repeat_ngram_size=3,
                early_stopping=True,
            )
        return normalize(self.tokenizer.decode(output[0], skip_special_tokens=True))

    def summarize(self, title, content):
        source = normalize(content)
        if len(source.split()) < 25:
            return source, "source_text_too_short"
        pieces = chunks(source)
        if len(pieces) == 1:
            result = self.one_summary(pieces[0])
        else:
            first_pass = [self.one_summary(piece, 25, 80) for piece in pieces]
            result = self.one_summary(" ".join(first_pass), 35, 110)
        return result, "passed"


def quality_status(content, summary, model_status):
    if model_status != "passed":
        return model_status
    if not summary or len(summary.split()) < 8:
        return "failed_too_short"
    if normalize(summary).casefold() == normalize(content).casefold():
        return "source_text_only"
    return "passed"


def read_completed_count(output_path):
    if not output_path.exists() or output_path.stat().st_size == 0:
        return 0
    with output_path.open(encoding="utf-8", newline="") as handle:
        return max(0, sum(1 for _ in handle) - 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    args = parser.parse_args()

    source_path = Path(args.source)
    output_path = Path(args.destination)
    completed = read_completed_count(output_path)
    summarizer = LocalSummarizer()

    with source_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or "content" not in reader.fieldnames:
            raise ValueError("Source must have a content column.")
        fieldnames = list(reader.fieldnames) + [c for c in SUMMARY_COLUMNS if c not in reader.fieldnames]
        output_mode = "a" if completed else "w"
        with output_path.open(output_mode, encoding="utf-8", newline="") as destination:
            writer = csv.DictWriter(destination, fieldnames=fieldnames)
            if not completed:
                writer.writeheader()

            processed = 0
            for index, row in enumerate(reader):
                if index < completed:
                    continue
                summary, model_status = summarizer.summarize(row.get("title", ""), row.get("content", ""))
                row["summary"] = summary
                row["summary_method"] = "local_bart_large_cnn_content_only"
                row["summary_quality_status"] = quality_status(row.get("content", ""), summary, model_status)
                writer.writerow(row)
                processed += 1
                if processed % args.checkpoint_every == 0:
                    destination.flush()
                    os.fsync(destination.fileno())
                    print(json.dumps({"completed": completed + processed, "device": summarizer.device}), flush=True)
                if args.limit is not None and processed >= args.limit:
                    break

    print(json.dumps({"complete": True, "rows_this_run": processed, "total_rows_written": completed + processed}), flush=True)


if __name__ == "__main__":
    main()
