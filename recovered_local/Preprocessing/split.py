"""Create leakage-aware, stratified CSV splits from the labeled source."""

import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["source_row", "cluster_id", "cluster_label", "label_id", "title", "summary"]


def normalized_title(value):
    return re.sub(r"\s+", " ", value).strip().casefold()


def prepare_splits(config):
    source = Path(config["source_csv"])
    if not source.is_absolute():
        source = ROOT / source
    if not source.is_file():
        raise FileNotFoundError(f"Labeled input CSV not found: {source}")
    fractions = [config["train_fraction"], config["validation_fraction"], config["test_fraction"]]
    if any(x <= 0 for x in fractions) or abs(sum(fractions) - 1) > 1e-9:
        raise ValueError("Split fractions must be positive and sum to 1")

    excluded = {str(value) for value in config["excluded_cluster_ids"]}
    unique = {}
    counts = Counter()
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"title", "summary", "cluster_id", "cluster_label"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Input missing columns: {sorted(required - set(reader.fieldnames or []))}")
        for row in reader:
            counts["source_rows"] += 1
            cluster = row["cluster_id"].strip()
            if cluster in excluded:
                counts["excluded_cluster_rows"] += 1
                continue
            title, summary = row["title"].strip(), row["summary"].strip()
            if not (title and summary and cluster and row["cluster_label"].strip()):
                counts["missing_fields"] += 1
                continue
            key = normalized_title(title)
            if key in unique:
                counts["duplicate_titles"] += 1
                if unique[key]["cluster_id"] != cluster:
                    counts["duplicate_title_label_conflicts"] += 1
                continue
            unique[key] = {field: row.get(field, "") for field in FIELDS}
            unique[key].update(title=title, summary=summary, cluster_id=cluster,
                               cluster_label=row["cluster_label"].strip())

    rows = list(unique.values())
    labels_by_cluster = defaultdict(set)
    for row in rows:
        labels_by_cluster[row["cluster_id"]].add(row["cluster_label"])
    inconsistent = {k: sorted(v) for k, v in labels_by_cluster.items() if len(v) != 1}
    if inconsistent:
        raise ValueError(f"Cluster IDs have conflicting names: {inconsistent}")
    cluster_ids = sorted(labels_by_cluster, key=lambda x: int(x))
    if len(cluster_ids) < 2:
        raise ValueError("At least two labeled classes are required")
    id_by_cluster = {cluster: index for index, cluster in enumerate(cluster_ids)}
    by_class = defaultdict(list)
    for row in rows:
        row["label_id"] = str(id_by_cluster[row["cluster_id"]])
        by_class[row["label_id"]].append(row)

    rng = random.Random(config["seed"])
    splits = {"train": [], "val": [], "test": []}
    for label_id, group in sorted(by_class.items()):
        if len(group) < 10:
            raise ValueError(f"Class {label_id} has only {len(group)} unique titles")
        rng.shuffle(group)
        n_train = int(len(group) * fractions[0])
        n_val = int(len(group) * fractions[1])
        splits["train"].extend(group[:n_train])
        splits["val"].extend(group[n_train:n_train + n_val])
        splits["test"].extend(group[n_train + n_val:])
    output = ROOT / "Train-Test_Data"
    output.mkdir(exist_ok=True)
    for name, subset in splits.items():
        rng.shuffle(subset)
        with (output / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(subset)
    mapping = {str(id_by_cluster[c]): {"cluster_id": c, "name": next(iter(labels_by_cluster[c]))}
               for c in cluster_ids}
    summary = {
        "source_csv": str(source), "seed": config["seed"],
        "excluded_cluster_ids": sorted(excluded), "fractions": dict(zip(splits, fractions)),
        "filter_counts": dict(counts), "label_mapping": mapping,
        "split_sizes": {name: len(subset) for name, subset in splits.items()},
        "class_distribution": {name: dict(Counter(row["label_id"] for row in subset))
                               for name, subset in splits.items()},
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
