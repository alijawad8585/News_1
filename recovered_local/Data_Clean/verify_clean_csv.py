import csv
import hashlib
import sys


csv.field_size_limit(2_147_483_647)
path = sys.argv[1]
seen = set()
total = real = augmented = duplicate_pairs = 0
empty_by_column = {}
columns = []

with open(path, encoding="utf-8-sig", newline="") as handle:
    reader = csv.DictReader(handle)
    columns = reader.fieldnames or []
    empty_by_column = {column: 0 for column in columns}
    for row in reader:
        total += 1
        for column in columns:
            if not (row.get(column) or "").strip():
                empty_by_column[column] += 1
        real += row["is_augmented"] == "0"
        augmented += row["is_augmented"] == "1"
        key = hashlib.sha256(
            (row["title"] + "\n" + row["content"]).casefold().encode("utf-8")
        ).hexdigest()
        duplicate_pairs += key in seen
        seen.add(key)

print(f"total={total}")
print(f"real={real}")
print(f"augmented={augmented}")
print(f"unique_title_content_pairs={len(seen)}")
print(f"exact_duplicate_title_content_pairs={duplicate_pairs}")
for column in columns:
    print(f"empty_{column}={empty_by_column[column]}")
