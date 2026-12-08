"""Resume-safe title-and-content article summarization for Google Colab T4 GPU.

In Google Colab, first run:
    !pip -q install -U transformers sentencepiece accelerate

Then upload this file (and the source CSV) to Google Drive and run, for example:
    !python colab_t4_title_content_summarizer.py \
        --source /content/drive/MyDrive/cleaned_news_dataset_64550.csv \
        --destination /content/drive/MyDrive/AI_Agent_Output/news_with_summaries.csv

Select Runtime > Change runtime type > T4 GPU before running. The source CSV is
never changed. The destination CSV is checkpointed and a rerun resumes safely.
"""

from __future__ import annotations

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
EXTRA_COLUMNS = ["summary", "summary_method", "summary_quality_status"]
SUMMARY_SENTENCE_LIMIT = 5


def clean_text(value: object) -> str:
    """Flatten CSV text without inventing or removing words."""
    return re.sub(r"\s+", " ", str(value or "")).strip()


def split_article(content: str, max_characters: int = 3_000) -> list[str]:
    """Split content at word boundaries to remain inside BART's input limit."""
    words = clean_text(content).split()
    parts: list[str] = []
    current: list[str] = []
    current_size = 0

    for word in words:
        if current and current_size + len(word) + 1 > max_characters:
            parts.append(" ".join(current))
            current, current_size = [], 0
        current.append(word)
        current_size += len(word) + 1
    if current:
        parts.append(" ".join(current))
    return parts or [""]


def limit_sentences(text: str, maximum: int = SUMMARY_SENTENCE_LIMIT) -> str:
    """Return no more than `maximum` complete sentences from generated text."""
    sentences = re.split(r"(?<=[.!?])\s+", clean_text(text))
    return " ".join(sentence for sentence in sentences[:maximum] if sentence).strip()


class BartSummarizer:
    def __init__(self, batch_size: int) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, torch_dtype=dtype).to(self.device)
        self.model.eval()

    def generate_many(self, texts: list[str], min_length: int, max_length: int) -> list[str]:
        summaries: list[str] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            encoded = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            ).to(self.device)
            with torch.inference_mode():
                generated = self.model.generate(
                    **encoded,
                    num_beams=4,
                    do_sample=False,
                    min_length=min_length,
                    max_length=max_length,
                    no_repeat_ngram_size=3,
                    early_stopping=True,
                )
            summaries.extend(clean_text(self.tokenizer.decode(item, skip_special_tokens=True)) for item in generated)
        return summaries

    def summarize(self, title: str, content: str) -> tuple[str, str]:
        title = clean_text(title)
        content = clean_text(content)
        if len(content.split()) < 25:
            return content, "source_text_too_short"

        # The title is deliberately included in every chunk, so it guides the summary.
        chunks = split_article(content)
        chunk_inputs = [f"Title: {title}\nArticle: {chunk}" for chunk in chunks]
        first_pass = self.generate_many(chunk_inputs, min_length=20, max_length=70)
        final_input = f"Title: {title}\nArticle summaries: {' '.join(first_pass)}"
        # Generate enough text for five sentences, then keep only the first five.
        summary = self.generate_many([final_input], min_length=80, max_length=160)[0]
        summary = limit_sentences(summary)

        if len(summary.split()) < 8:
            return summary, "failed_too_short"
        return summary, "passed"


def completed_rows(path: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return 0
    with path.open(encoding="utf-8", newline="") as output_file:
        return max(0, sum(1 for _ in output_file) - 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize CSV articles with title + content using local BART.")
    parser.add_argument("--source", required=True, type=Path, help="CSV containing title and content columns")
    parser.add_argument("--destination", required=True, type=Path, help="New CSV that will contain summaries")
    parser.add_argument("--batch-size", type=int, default=4, help="T4-safe generation batch size; lower to 2 on OOM")
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--limit", type=int, default=None, help="Use for a small test, e.g. 10")
    args = parser.parse_args()

    if args.batch_size < 1 or args.checkpoint_every < 1:
        raise ValueError("--batch-size and --checkpoint-every must be at least 1")
    if not args.source.exists():
        raise FileNotFoundError(f"Source CSV not found: {args.source}")

    args.destination.parent.mkdir(parents=True, exist_ok=True)
    completed = completed_rows(args.destination)
    summarizer = BartSummarizer(args.batch_size)
    print(json.dumps({"device": summarizer.device, "resuming_after_rows": completed}), flush=True)

    with args.source.open(encoding="utf-8-sig", newline="") as source_file:
        reader = csv.DictReader(source_file)
        required_columns = {"title", "content"}
        if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
            raise ValueError("Source CSV must contain both title and content columns.")

        fieldnames = list(reader.fieldnames) + [column for column in EXTRA_COLUMNS if column not in reader.fieldnames]
        mode = "a" if completed else "w"
        with args.destination.open(mode, encoding="utf-8", newline="") as destination_file:
            writer = csv.DictWriter(destination_file, fieldnames=fieldnames)
            if not completed:
                writer.writeheader()

            processed = 0
            for source_index, row in enumerate(reader):
                if source_index < completed:
                    continue

                summary, status = summarizer.summarize(row.get("title", ""), row.get("content", ""))
                row["summary"] = summary
                row["summary_method"] = "bart_large_cnn_title_and_content_max_5_sentences"
                row["summary_quality_status"] = status
                writer.writerow(row)
                processed += 1

                if processed % args.checkpoint_every == 0:
                    destination_file.flush()
                    os.fsync(destination_file.fileno())
                    print(json.dumps({"completed": completed + processed, "device": summarizer.device}), flush=True)

                if args.limit is not None and processed >= args.limit:
                    break

    print(
        json.dumps(
            {
                "complete": True,
                "rows_this_run": processed,
                "total_rows_written": completed + processed,
                "output": str(args.destination),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
