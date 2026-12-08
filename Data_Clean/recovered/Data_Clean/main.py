"""Clean the combined news dataset and write a deduplicated CSV.

Usage:
    python -m Data_Clean.main

The source file is never changed.  The cleaned result is written to
``Clean_Data/clean_data.csv`` in the project root.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


BASE_DIR = Path(__file__).resolve().parents[1]
INPUT_FILE = BASE_DIR / "Scraper_Data/intermediate/new_data.csv"
OUTPUT_FILE = BASE_DIR / "Clean_Data/clean_data.csv"
FIELDS = [
    "title",
    "publish_date",
    "author",
    "content",
    "link",
    "scraped_at",
    "status",
    "error",
]
TRACKING_PARAMETERS = {"fbclid", "gclid", "dclid", "mc_cid", "mc_eid"}


def clean_text(value: str | None) -> str:
    """Trim a cell and collapse whitespace without changing its meaning."""
    return re.sub(r"\s+", " ", (value or "").strip())


def canonical_url(value: str) -> str:
    """Normalize a URL and discard common marketing/tracking parameters."""
    parsed = urlsplit(value.strip())
    query_items = [
        (key, item)
        for key, item in parse_qsl(parsed.query, keep_blank_values=True)
        if not key.lower().startswith("utm_") and key.lower() not in TRACKING_PARAMETERS
    ]
    path = parsed.path.rstrip("/") or "/"
    return urlunsplit(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            path,
            urlencode(sorted(query_items)),
            "",
        )
    )


def record_quality(row: dict[str, str]) -> tuple[int, int, int, int]:
    """Prefer the most complete copy when the same article appears repeatedly."""
    return (
        int(bool(row["publish_date"])),
        int(bool(row["author"])),
        len(row["content"]),
        len(row["title"]),
    )


def clean_row(source: dict[str, str | None]) -> dict[str, str]:
    row = {field: clean_text(source.get(field)) for field in FIELDS}
    row["link"] = canonical_url(row["link"])
    row["status"] = row["status"].lower()
    return row


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file was not found: {INPUT_FILE}")

    csv.field_size_limit(2**31 - 1)
    stats = Counter()
    best_by_key: dict[str, dict[str, str]] = {}

    with INPUT_FILE.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"Unexpected columns: {reader.fieldnames}")

        for source_row in reader:
            stats["input_rows"] += 1
            row = clean_row(source_row)

            # Failed scraper responses cannot be used as news articles.
            if row["status"] != "success":
                stats["removed_non_success"] += 1
                continue
            if not row["title"] or not row["content"] or not row["link"]:
                stats["removed_incomplete"] += 1
                continue

            # URLs are the preferred identity.  A content fingerprint still protects
            # against a repeated article when a source URL is missing or malformed.
            identity = row["link"] or "content:" + sha256(
                row["content"].encode("utf-8")
            ).hexdigest()
            current = best_by_key.get(identity)
            if current is None:
                best_by_key[identity] = row
            elif record_quality(row) > record_quality(current):
                best_by_key[identity] = row
                stats["replaced_lower_quality_duplicate"] += 1
            else:
                stats["removed_duplicate"] += 1

    cleaned_rows = sorted(
        best_by_key.values(), key=lambda row: (row["publish_date"], row["link"])
    )
    with OUTPUT_FILE.open("w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(cleaned_rows)

    stats["output_rows"] = len(cleaned_rows)
    print(f"Input rows: {stats['input_rows']}")
    print(f"Removed non-success rows: {stats['removed_non_success']}")
    print(f"Removed incomplete rows: {stats['removed_incomplete']}")
    print(f"Removed duplicate rows: {stats['removed_duplicate']}")
    print(f"Replaced lower-quality duplicates: {stats['replaced_lower_quality_duplicate']}")
    print(f"Clean rows written: {stats['output_rows']}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
