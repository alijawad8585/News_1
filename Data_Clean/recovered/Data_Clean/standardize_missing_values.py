"""Create a non-empty metadata version of the cleaned article dataset.

Missing source values are labeled explicitly; this avoids inventing article facts
while making every cell suitable for CSV consumers that reject blank fields.
"""

import csv
import sys


csv.field_size_limit(2_147_483_647)
source_path, destination_path = sys.argv[1:3]

DEFAULTS = {
    "publish_date": "Not available",
    "author": "Not available",
    "link": "Not available",
    "scraped_at": "Not available",
    "status": "Not available",
    "error": "No error recorded",
    "source": "Not available",
    "origin": "Not available",
    "time": "Not available",
    "parent_article_id": "Not applicable (original article)",
}

with open(source_path, encoding="utf-8-sig", newline="") as source, open(
    destination_path, "w", encoding="utf-8", newline=""
) as destination:
    reader = csv.DictReader(source)
    columns = reader.fieldnames
    if not columns:
        raise ValueError("Input CSV has no header.")
    writer = csv.DictWriter(destination, fieldnames=columns, extrasaction="raise")
    writer.writeheader()
    for row in reader:
        for column, replacement in DEFAULTS.items():
            if column in row and not (row[column] or "").strip():
                row[column] = replacement
        writer.writerow(row)

print(f"Created: {destination_path}")
