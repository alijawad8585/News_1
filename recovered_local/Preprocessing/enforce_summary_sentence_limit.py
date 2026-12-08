"""Apply a hard maximum sentence count to an existing CSV summary column."""

from __future__ import annotations

import argparse
import csv
import os
import re
from pathlib import Path


csv.field_size_limit(2_147_483_647)


def cap_summary(text: str, maximum: int) -> str:
    sentences = [item.strip() for item in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if item.strip()]
    return " ".join(sentences[:maximum])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--maximum", type=int, default=5)
    args = parser.parse_args()
    if args.maximum < 1:
        raise ValueError("--maximum must be at least 1")

    temporary = args.csv.with_suffix(args.csv.suffix + ".tmp")
    with args.csv.open(encoding="utf-8-sig", newline="") as source, temporary.open(
        "w", encoding="utf-8-sig", newline=""
    ) as destination:
        reader = csv.DictReader(source)
        if not reader.fieldnames or "summary" not in reader.fieldnames:
            raise ValueError("CSV must contain a summary column.")
        writer = csv.DictWriter(destination, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            row["summary"] = cap_summary(row.get("summary", ""), args.maximum)
            writer.writerow(row)
    os.replace(temporary, args.csv)
    print(f"Capped summaries at {args.maximum} sentences: {args.csv}")


if __name__ == "__main__":
    main()
