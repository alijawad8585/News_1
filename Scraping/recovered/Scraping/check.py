from pathlib import Path
import csv
from collections import Counter

csv.field_size_limit(2**31 - 1)   # lambay articles ke liye
path = Path(__file__).resolve().parents[1] / "Scraper_Data/scrapped_data.csv"

rows = {}
total = 0
with open(path, newline="", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        total += 1
        # same link dobara ho to success wali row rakho
        if rows.get(row["link"], {}).get("status") != "success":
            rows[row["link"]] = row

print("Total rows:", total)
print("Unique links:", len(rows))

print("\nStatus:")
for status, count in Counter(r["status"] for r in rows.values()).most_common():
    print(f"  {status}: {count}")

good = [r for r in rows.values() if r["status"] == "success"]
print("\nSuccess articles:", len(good))
for col in ["title", "publish_date", "author", "content"]:
    filled = sum(1 for r in good if (r[col] or "").strip())
    print(f"  {col}: {filled} filled, {len(good) - filled} empty")

if good:
    print("\nSample title:", good[0]["title"])
    print("Sample content:", good[0]["content"][:300])