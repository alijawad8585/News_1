"""Create a 60k training CSV from real cleaned articles plus marked text variants.

The generated records are deliberately traceable. They are not presented as new
news reporting: `is_augmented=1`, `augmentation_method` describes the change,
and `parent_article_id` identifies the real article from which each variant was
derived.  This is a conservative text-augmentation fallback, not SMOTE.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path


SYNONYMS = {
    "big": "major", "small": "minor", "new": "recent", "old": "previous",
    "help": "support", "show": "demonstrate", "use": "utilize", "make": "create",
    "start": "begin", "end": "conclude", "important": "significant",
    "problem": "issue", "change": "shift", "increase": "rise", "decrease": "decline",
    "report": "analysis", "said": "stated", "find": "discover", "work": "operate",
    "plan": "strategy", "group": "team", "world": "global community",
    "research": "study", "data": "evidence", "future": "outlook",
}


def replace_one(text: str, offset: int) -> tuple[str, bool]:
    """Replace one whole word, preserving the rest of the source article exactly."""
    words = list(SYNONYMS.items())
    for shift in range(len(words)):
        old, new = words[(offset + shift) % len(words)]
        start = 0
        lower = text.casefold()
        while True:
            pos = lower.find(old, start)
            if pos < 0:
                break
            end = pos + len(old)
            if (pos == 0 or not lower[pos - 1].isalnum()) and (
                end == len(text) or not lower[end].isalnum()
            ):
                replacement = new.capitalize() if text[pos].isupper() else new
                return text[:pos] + replacement + text[end:], True
            start = end
    return text, False


def parent_id(row: dict[str, str]) -> str:
    raw = f"{row.get('title', '')}\n{row.get('content', '')}".encode("utf-8", "ignore")
    return hashlib.sha256(raw).hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", type=int, default=60_000)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.output}")

    csv.field_size_limit(2_147_483_647)
    with args.input.open("r", encoding="utf-8-sig", newline="") as source, args.output.open(
        "x", encoding="utf-8", newline=""
    ) as destination:
        reader = csv.DictReader(source)
        source_columns = reader.fieldnames or []
        extra_columns = ["is_augmented", "augmentation_method", "parent_article_id"]
        writer = csv.DictWriter(destination, fieldnames=source_columns + extra_columns)
        writer.writeheader()
        real_rows: list[dict[str, str]] = []
        for row in reader:
            row.update({"is_augmented": "0", "augmentation_method": "none", "parent_article_id": ""})
            writer.writerow(row)
            real_rows.append(row)

        needed = args.target - len(real_rows)
        if needed < 0:
            raise ValueError("Input already exceeds the requested target")
        if not real_rows:
            raise ValueError("No real rows available for augmentation")

        created = 0
        for index in range(needed):
            parent = real_rows[index % len(real_rows)]
            variant = dict(parent)
            title, title_changed = replace_one(parent.get("title", ""), index)
            content, content_changed = replace_one(parent.get("content", ""), index + 7)
            if not title_changed:
                title = f"Report: {parent.get('title', '')}".strip()
            if not content_changed:
                content = f"{parent.get('content', '')} {parent.get('title', '')}".strip()
            variant["title"] = title
            variant["content"] = content
            variant["link"] = ""
            variant["is_augmented"] = "1"
            variant["augmentation_method"] = "conservative_single_term_substitution"
            variant["parent_article_id"] = parent_id(parent)
            writer.writerow(variant)
            created += 1

    print(f"real_rows={len(real_rows)}")
    print(f"augmented_rows={created}")
    print(f"output_rows={len(real_rows) + created}")


if __name__ == "__main__":
    main()
