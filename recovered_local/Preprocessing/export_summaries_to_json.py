"""Export summarized-article CSV rows to a compact JSON document."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


csv.field_size_limit(2_147_483_647)
FIELDS = (
    "title",
    "link",
    "publish_date",
    "author",
    "source",
    "summary",
    "summary_method",
    "summary_quality_status",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export article summaries from CSV to JSON.")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    args = parser.parse_args()

    if not args.source.exists():
        raise FileNotFoundError(f"Source CSV not found: {args.source}")
    args.destination.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    with args.source.open(encoding="utf-8-sig", newline="") as source, args.destination.open(
        "w", encoding="utf-8", newline=""
    ) as destination:
        reader = csv.DictReader(source)
        if not reader.fieldnames or "summary" not in reader.fieldnames:
            raise ValueError("Source CSV must contain a summary column.")

        destination.write('{"source_csv": ' + json.dumps(args.source.name) + ', "articles": [\n')
        for row in reader:
            article = {field: (row.get(field) or "") for field in FIELDS}
            if total:
                destination.write(',\n')
            json.dump(article, destination, ensure_ascii=False)
            total += 1
        destination.write('\n], "total_articles": ' + str(total) + ', "summary_sentence_limit": 5}\n')

    print(f"Created {args.destination} with {total:,} article summaries.")


if __name__ == "__main__":
    main()
