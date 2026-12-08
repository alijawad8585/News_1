"""Create a quality-controlled 60k article CSV from the combined source data.

SMOTE is intentionally not used here: the input has no class/target column, and
synthetic interpolation of unlabeled article text would not produce trustworthy
articles.  The script retains real source articles, normalizes text, removes
exact duplicates, and writes a transparent quality report alongside the output.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
import sys
from collections import Counter
from pathlib import Path


CSV_COLUMNS = [
    "title",
    "publish_date",
    "author",
    "content",
    "link",
    "scraped_at",
    "status",
    "error",
    "source",
    "origin",
    "time",
]
OUTPUT_COLUMNS = CSV_COLUMNS + ["quality_score"]
WHITESPACE = re.compile(r"\s+")
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
TRACKING_QUERY = re.compile(r"([?&])(utm_[^=&]+|fbclid|gclid|mc_[^=&]+)=[^&]*", re.I)


def clean_text(value: object) -> str:
    """Remove unsafe control characters and normalize whitespace without rewriting prose."""
    text = html.unescape(str(value or ""))
    text = CONTROL_CHARS.sub(" ", text)
    return WHITESPACE.sub(" ", text).strip()


def canonical_url(value: str) -> str:
    value = clean_text(value)
    if not value:
        return ""
    value = TRACKING_QUERY.sub(r"\1", value)
    value = re.sub(r"[?&]$", "", value)
    return value.rstrip("/").lower()


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="ignore")).hexdigest()


def score(title: str, content: str, link: str, author: str, published: str) -> int:
    """Simple transparent quality score; no model-generated text is introduced."""
    points = 0
    if len(title) >= 12:
        points += 2
    if len(content) >= 300:
        points += 4
    if len(content) >= 1000:
        points += 2
    if link:
        points += 1
    if author:
        points += 1
    if published:
        points += 1
    return points


def normalized_row(raw: dict[str, str]) -> dict[str, str]:
    row = {column: clean_text(raw.get(column, "")) for column in CSV_COLUMNS}
    # Preserve articles with a missing headline by deriving a descriptive title
    # from the existing article body; this does not fabricate article content.
    if not row["title"] and row["content"]:
        row["title"] = row["content"][:160].rsplit(" ", 1)[0] or row["content"][:160]
    return row


def audit(input_path: Path) -> dict[str, object]:
    """Count all quality and exact-deduplication outcomes without writing a CSV."""
    csv.field_size_limit(min(sys.maxsize, 2_147_483_647))
    counters: Counter[str] = Counter()
    seen_urls: set[str] = set()
    seen_texts: set[str] = set()
    with input_path.open("r", encoding="utf-8-sig", newline="") as source_file:
        reader = csv.DictReader(source_file)
        missing = set(CSV_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing expected columns: {sorted(missing)}")
        for raw in reader:
            counters["input_rows"] += 1
            row = normalized_row(raw)
            if not row["content"]:
                counters["empty_content"] += 1
                continue
            if len(row["content"]) < 80:
                counters["short_content_under_80"] += 1
                continue
            url_key = canonical_url(row["link"])
            text_key = digest(f"{row['title'].casefold()}\n{row['content'].casefold()}")
            if (url_key and url_key in seen_urls) or text_key in seen_texts:
                counters["exact_duplicates"] += 1
                continue
            if url_key:
                seen_urls.add(url_key)
            seen_texts.add(text_key)
            counters["unique_usable_real_articles"] += 1
    return dict(counters)


def run(input_path: Path, output_path: Path, target: int) -> dict[str, object]:
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")
    if target <= 0:
        raise ValueError("target must be positive")

    csv.field_size_limit(min(sys.maxsize, 2_147_483_647))
    counters: Counter[str] = Counter()
    seen_urls: set[str] = set()
    seen_texts: set[str] = set()

    # Stream straight to the final result. Keeping a second full-size temporary
    # CSV is unnecessary and can exhaust storage for a 500 MB source file.
    with input_path.open("r", encoding="utf-8-sig", newline="") as source_file, output_path.open(
        "x", encoding="utf-8", newline=""
    ) as output_file:
        reader = csv.DictReader(source_file)
        missing = set(CSV_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing expected columns: {sorted(missing)}")
        writer = csv.DictWriter(output_file, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for raw in reader:
            counters["scanned_rows"] += 1
            row = normalized_row(raw)
            if len(row["content"]) < 80:
                counters["excluded_insufficient_content"] += 1
                continue

            url_key = canonical_url(row["link"])
            text_key = digest(f"{row['title'].casefold()}\n{row['content'].casefold()}")
            if (url_key and url_key in seen_urls) or text_key in seen_texts:
                counters["excluded_exact_duplicates"] += 1
                continue

            if url_key:
                seen_urls.add(url_key)
            seen_texts.add(text_key)
            row["quality_score"] = str(score(
                row["title"], row["content"], url_key, row["author"], row["publish_date"]
            ))
            writer.writerow(row)
            counters["unique_usable_rows"] += 1
            if counters["unique_usable_rows"] == target:
                break

    if counters["unique_usable_rows"] < target:
        output_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Only {counters['unique_usable_rows']} usable unique real articles are available; "
            f"cannot truthfully create {target} without synthetic text."
        )

    counters["output_rows"] = target
    return {
        "input": str(input_path),
        "output": str(output_path),
        "target_rows": target,
        "results": dict(counters),
        "deduplication": "Exact duplicate title+content fingerprint; duplicate canonical URL when available.",
        "text_cleaning": "HTML entity decoding, control-character removal, whitespace normalization.",
        "smote_applied": False,
        "smote_reason": "No class/target column exists. SMOTE on unlabeled article text would be invalid.",
        "augmentation_applied": False,
        "augmentation_reason": "At least the requested number of real, unique articles were available; synthetic news text was not introduced.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", type=int, default=60_000)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.audit:
        print(json.dumps(audit(args.input), indent=2))
        return
    report = run(args.input, args.output, args.target)
    report_path = args.output.with_name(f"{args.output.stem}_quality_report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
