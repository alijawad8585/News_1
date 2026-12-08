"""Create a leakage-safe, original-article-only copy for model training.

This intentionally excludes rows generated through text augmentation.  It also
omits augmentation-only bookkeeping columns so training code receives only
article fields.  The source file is never modified.
"""

import csv
import sys


csv.field_size_limit(2_147_483_647)
source_path, destination_path = sys.argv[1:3]

DROP_COLUMNS = {
    "is_augmented",
    "augmentation_method",
    "parent_article_id",
    "quality_score",
}

with open(source_path, encoding="utf-8-sig", newline="") as source, open(
    destination_path, "w", encoding="utf-8", newline=""
) as destination:
    reader = csv.DictReader(source)
    if not reader.fieldnames:
        raise ValueError("Input CSV has no header.")

    columns = [column for column in reader.fieldnames if column not in DROP_COLUMNS]
    writer = csv.DictWriter(destination, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()

    kept = 0
    skipped_augmented = 0
    skipped_invalid = 0
    for row in reader:
        if (row.get("is_augmented") or "").strip().lower() == "true":
            skipped_augmented += 1
            continue
        if not (row.get("title") or "").strip() or not (row.get("content") or "").strip():
            skipped_invalid += 1
            continue
        writer.writerow(row)
        kept += 1

print(
    f"Created: {destination_path}\n"
    f"Real articles kept: {kept}\n"
    f"Augmented rows excluded: {skipped_augmented}\n"
    f"Invalid rows excluded: {skipped_invalid}"
)
