"""CPU-aware helpers for the accompanying news clustering notebook.

Importable functions keep Windows multiprocessing safe in Jupyter.
Only title and summary are used as clustering features.
"""
from __future__ import annotations

import hashlib
import html
import json
import os
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

CLEANING_VERSION = "semantic-news-v2"


def clean_text(value):
    """Preserve names, numbers, negation and punctuation needed by transformers."""
    text = unicodedata.normalize("NFKC", html.unescape(str(value)))
    text = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text, flags=re.I)
    text = "".join(" " if unicodedata.category(c) in {"Cc", "Cf"} else c for c in text)
    return re.sub(r"\s+", " ", text).strip()


def remove_boilerplate(text):
    # Narrow patterns observed in this CSV; don't delete legitimate cookie/news stories.
    patterns = [r"(?:Use|Log in above or subscribe to) (?:the )?Daily Discussion\b.*?(?:[.!?](?:\s|$)|$)",
                r"The Daily Discussion is\b.*?(?:[.!?](?:\s|$)|$)",
                r"This week's Daily Discussion includes\b.*?(?:[.!?](?:\s|$)|$)",
                r"Use the weekly Newsquiz\b.*?(?:[.!?](?:\s|$)|$)"]
    for pattern in patterns:
        text = re.sub(pattern, " ", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def prepare_articles(raw, config):
    df = raw.copy()
    for column in ("title", "summary"):
        df[column + "_clean"] = df[column].fillna("").map(clean_text)
    original_clean = df.summary_clean.copy()
    df['summary_clean'] = df.summary_clean.map(remove_boilerplate)
    df['boilerplate_removed'] = df.summary_clean.ne(original_clean)
    reason = pd.Series("", index=df.index, dtype=object)
    placeholders = {"", "none", "null", "nan", "n/a", "na", "undefined", "no summary available"}
    missing = df.title_clean.str.casefold().isin(placeholders) | df.summary_clean.str.casefold().isin(placeholders)
    reason.loc[missing] = "missing_title_or_summary"
    broken = df.title_clean.str.contains('\ufffd', regex=False) | df.summary_clean.str.contains('\ufffd', regex=False)
    reason.loc[reason.eq('') & broken] = 'broken_unicode_text'
    if config.get("exclude_failed_quality", True) and "summary_quality_status" in df:
        failed = df.summary_quality_status.str.strip().str.lower().str.startswith("failed")
        reason.loc[reason.eq("") & failed] = "failed_summary_quality"
    word_count = df.summary_clean.str.findall(r"\b\w+\b").str.len()
    letters = df.summary_clean.map(lambda s: sum(c.isalpha() for c in s) / max(len(s), 1))
    low = (word_count < config.get("min_summary_words", 12)) | (letters < 0.45)
    reason.loc[reason.eq("") & low] = "short_or_nontext_summary"
    if config.get("deduplicate", True):
        eligible = df.loc[reason.eq("")]
        key = eligible.title_clean.str.casefold() + "\x1f" + eligible.summary_clean.str.casefold()
        reason.loc[key.index[key.duplicated()]] = "duplicate_title_summary"
        # Long identical summaries contain no additional semantic information.
        eligible = df.loc[reason.eq("") & (word_count >= 30)]
        key = eligible.summary_clean.str.casefold()
        reason.loc[key.index[key.duplicated()]] = "duplicate_long_summary"
        eligible = df.loc[reason.eq('') & (df.title_clean.str.split().str.len() >= 4)]
        key = eligible.title_clean.str.casefold().str.replace(r'[^\w\s]', '', regex=True).str.replace(r'\s+', ' ', regex=True).str.strip()
        reason.loc[key.index[key.duplicated()]] = 'duplicate_normalized_title'
    rejected = df.loc[reason.ne("")].copy()
    rejected["exclusion_reason"] = reason.loc[rejected.index]
    df = df.loc[reason.eq("")].reset_index(drop=True)
    # Many summaries already start with their title: avoid double weighting it.
    def join_fields(row):
        title, summary = row.title_clean, row.summary_clean
        if summary.casefold().startswith(title.casefold()):
            return summary
        return title.rstrip(".?! ") + ". " + summary
    df["model_text"] = df.apply(join_fields, axis=1)
    return df, rejected


def cpu_plan():
    import psutil
    available = os.cpu_count() or 1
    try:
        available = min(available, len(psutil.Process().cpu_affinity()))
    except (AttributeError, psutil.Error):
        pass
    # Exact divisors use the full budget while bounding model replicas and RAM.
    ram_workers = max(1, int(psutil.virtual_memory().available / (1.5 * 1024**3)))
    workers = max(w for w in range(1, min(4, available, ram_workers) + 1) if available % w == 0)
    return {"logical_cpus": available, "physical_cores": psutil.cpu_count(logical=False),
            "embedding_workers": workers, "threads_per_worker": available // workers,
            "available_ram_gb": round(psutil.virtual_memory().available / 1024**3, 2)}


def _encode_piece(texts, model_path, threads, batch_size, max_length):
    # Each worker owns a model and a disjoint input slice. No nested process pools.
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from threadpoolctl import threadpool_limits
    import torch
    from sentence_transformers import SentenceTransformer
    global _WORKER_MODEL
    torch.set_num_threads(threads)
    if "_WORKER_MODEL" not in globals() or _WORKER_MODEL[0] != model_path:
        _WORKER_MODEL = (model_path, SentenceTransformer(model_path, device="cpu", local_files_only=True))
    model = _WORKER_MODEL[1]
    model.max_seq_length = max_length
    tokenizer = model.tokenizer
    budget = max_length - tokenizer.num_special_tokens_to_add(pair=False)
    tokenized = tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
    chunks, owners, weights = [], [], []
    long_rows = 0
    # Disjoint chunks avoid silent truncation and overlap-induced over-weighting.
    for row, ids in enumerate(tokenized):
        long_rows += int(len(ids) > budget)
        for offset in range(0, max(len(ids), 1), budget):
            piece = ids[offset:offset + budget]
            chunks.append(texts[row] if len(ids) <= budget else tokenizer.decode(piece, skip_special_tokens=True))
            owners.append(row)
            weights.append(max(len(piece), 1))
    with threadpool_limits(limits=threads):
        vectors = model.encode(chunks, batch_size=batch_size, show_progress_bar=False,
                               convert_to_numpy=True, normalize_embeddings=True, device="cpu")
    result = np.zeros((len(texts), vectors.shape[1]), dtype=np.float32)
    np.add.at(result, owners, vectors * np.asarray(weights, dtype=np.float32)[:, None])
    result /= np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-12)
    return result, {"pid": os.getpid(), "rows": len(texts), "chunks": len(chunks),
                    "long_rows": long_rows, "threads": torch.get_num_threads()}


def encode_articles(texts, config, cache_dir, plan):
    from joblib import Parallel, delayed, parallel_config
    from sentence_transformers import SentenceTransformer
    import sentence_transformers
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Prefer the existing local cache. Online fallback downloads public weights only.
    try:
        model = SentenceTransformer(config["embedding_model"], device="cpu", local_files_only=True)
    except OSError:
        model = SentenceTransformer(config["embedding_model"], device="cpu")
    max_length = int(model.max_seq_length)
    model_hash = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        model_hash.update(name.encode())
        model_hash.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    identity = {"model": config["embedding_model"], "weights_sha256": model_hash.hexdigest(),
                "max_seq_length": max_length, "cleaning_version": CLEANING_VERSION,
                "pooling": "token_count_weighted_nonoverlapping_chunks_l2_v1",
                "sentence_transformers_version": sentence_transformers.__version__,
                "input_columns": ["title", "summary"]}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
    for text in texts:
        encoded = text.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    key = digest.hexdigest()
    array_path, meta_path = cache_dir / f"{key}.npy", cache_dir / f"{key}.json"
    if array_path.exists() and meta_path.exists():
        X = np.load(array_path, allow_pickle=False)
        if X.ndim == 2 and len(X) == len(texts) and np.isfinite(X).all() and np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-4):
            info = json.loads(meta_path.read_text(encoding="utf-8"))
            info["cache_hit"] = True
            print("Verified embedding cache:", array_path, flush=True)
            return X, info
    model_path = cache_dir / ("model_" + identity["weights_sha256"][:16])
    if not (model_path / "modules.json").exists():
        model.save(str(model_path))
    del model
    started = time.perf_counter()
    size = config.get("embedding_chunk_rows", 1024)
    pieces = [texts[i:i + size] for i in range(0, len(texts), size)]
    print(f"Encoding {len(texts):,} articles, {len(pieces)} tasks, {plan['embedding_workers']} CPU workers x {plan['threads_per_worker']} threads", flush=True)
    blocks, audit = [], []
    with parallel_config(backend="loky", n_jobs=plan["embedding_workers"], inner_max_num_threads=plan["threads_per_worker"]):
        stream = Parallel(return_as="generator", batch_size=1)(
            delayed(_encode_piece)(p, str(model_path.resolve()), plan["threads_per_worker"], config["embedding_batch_size"], max_length)
            for p in pieces)
        for index, (block, stats) in enumerate(stream, 1):
            blocks.append(block)
            audit.append(stats)
            print(f"Embedding task {index}/{len(pieces)} complete ({sum(a['rows'] for a in audit):,} rows)", flush=True)
    # Release model replicas before K-Means starts.
    from joblib.externals.loky import get_reusable_executor
    get_reusable_executor().shutdown(wait=True)
    X = np.ascontiguousarray(np.vstack(blocks), dtype=np.float32)
    info = {**identity, "cache_key": key, "cache_hit": False, "shape": list(X.shape),
            "seconds": time.perf_counter() - started, "cpu_plan": plan,
            "worker_pids": sorted(set(a["pid"] for a in audit)),
            "observed_worker_threads": sorted(set(a["threads"] for a in audit)),
            "long_articles_chunked": sum(a["long_rows"] for a in audit),
            "encoded_chunks": sum(a["chunks"] for a in audit)}
    if not np.isfinite(X).all() or not np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-4):
        raise ValueError("Invalid embeddings; cache was not saved")
    tmp = array_path.with_suffix(".tmp.npy")
    np.save(tmp, X)
    tmp.replace(array_path)
    meta_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return X, info


def distance_outliers(features, predicted, centers, multiplier=3.5, min_cluster_size=30):
    predicted = np.asarray(predicted, dtype=int)
    distances = np.linalg.norm(features - centers[predicted], axis=1)
    mask = np.zeros(len(predicted), dtype=bool)
    thresholds = {}
    for cid in np.unique(predicted):
        idx = np.flatnonzero(predicted == cid)
        values = distances[idx]
        median = np.median(values)
        mad = np.median(np.abs(values - median))
        q1, q3 = np.quantile(values, [0.25, 0.75])
        threshold = max(median + multiplier * 1.4826 * mad, q3 + 1.5 * (q3 - q1), median + 1e-6)
        thresholds[int(cid)] = float(threshold)
        if len(idx) >= min_cluster_size:
            mask[idx] = values > threshold
    labels = predicted.copy()
    labels[mask] = -1
    return labels, distances, mask, thresholds


def evaluate(features, labels, sample_size=2000, seed=42):
    from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
    labels = np.asarray(labels)
    ids = np.flatnonzero(labels != -1)
    sample = np.random.default_rng(seed).choice(ids, min(len(ids), sample_size), replace=False)
    y = labels[sample]
    scores = {"clusters": int(len(np.unique(labels[ids]))), "coverage": float(len(ids) / len(labels)),
              "noise_rate": float(1 - len(ids) / len(labels)), "evaluated_rows": len(sample),
              "silhouette": None, "davies_bouldin": None, "calinski_harabasz": None}
    if 2 <= len(np.unique(y)) < len(sample):
        scores.update(silhouette=float(silhouette_score(features[sample], y, metric="cosine")),
                      davies_bouldin=float(davies_bouldin_score(features[sample], y)),
                      calinski_harabasz=float(calinski_harabasz_score(features[sample], y)))
    return scores


def fit_candidate(features, k, config, threads):
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    from threadpoolctl import threadpool_limits
    started = time.perf_counter()
    with threadpool_limits(limits=threads):
        model = KMeans(n_clusters=k, n_init=config["n_init"], random_state=config["seed"], algorithm="lloyd")
        raw = model.fit_predict(features)
        # K selection uses UNFILTERED, identical sample rows for every candidate.
        scores = evaluate(features, raw, config["metric_sample"], config["seed"])
        repeat = KMeans(n_clusters=k, n_init=3, random_state=config["seed"] + 1).fit_predict(features)
        _, _, mask, _ = distance_outliers(features, raw, model.cluster_centers_, config["outlier_mad_multiplier"])
    return {"k": k, "inertia": float(model.inertia_), **scores,
            "stability_ari": float(adjusted_rand_score(raw, repeat)),
            "candidate_outlier_rate": float(mask.mean()), "smallest_cluster": int(np.bincount(raw).min()),
            "seconds": time.perf_counter() - started, "worker_pid": os.getpid(), "threads": threads}


def select_training_articles(df, target):
    """Exact, proportional selection without putting flagged outliers back in."""
    work = df.copy()
    eligible = work.cluster_id.ge(0) & ~work.review_outlier
    if int(eligible.sum()) < target:
        raise ValueError(f'Only {int(eligible.sum()):,} non-outlier articles remain, fewer than target {target:,}. '
                         'Add genuine articles or review exclusions; no padding or automatic reinstatement was done.')
    words = work.summary_clean.str.findall(r'\b\w+\b')
    repetition = words.map(lambda xs: 1 - len(set(w.casefold() for w in xs))/max(len(xs), 1))
    completeness = words.str.len().clip(upper=35) / 35
    distance_rank = work.groupby('raw_cluster_id').centroid_distance.rank(pct=True)
    work['selection_quality_score'] = .5*(1-distance_rank) + .3*(1-repetition) + .2*completeness
    sizes = work.loc[eligible].groupby('cluster_id').size().sort_index()
    quota_float = sizes * target / sizes.sum()
    quotas = np.floor(quota_float).astype(int)
    # Ensure each retained cluster is represented, including very small ones.
    quotas = quotas.clip(lower=1)
    while int(quotas.sum()) > target:
        cid = (quotas - quota_float).where(quotas > 1, -np.inf).idxmax()
        quotas.loc[cid] -= 1
    for _ in range(target - int(quotas.sum())):
        cid = (quota_float - quotas).where(quotas < sizes, -np.inf).idxmax()
        quotas.loc[cid] += 1
    keep = []
    for cid, quota in quotas.items():
        group = work.loc[eligible & work.cluster_id.eq(cid)]
        keep.extend(group.sort_values(['selection_quality_score','source_row'], ascending=[False,True]).head(int(quota)).index)
    work['selection_reason'] = np.where(eligible, 'lower_quality_rank_for_exact_target', 'distance_outlier_review')
    work.loc[keep, 'selection_reason'] = 'selected'
    # Union identical normalized titles or URLs, preventing transitive group leakage.
    parent = list(range(len(work)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for column in ['title_clean', 'link']:
        if column not in work: continue
        seen = {}
        for i, value in enumerate(work[column].fillna('').astype(str)):
            key = re.sub(r'[^\w\s]', '', value.casefold()) if column == 'title_clean' else value.strip()
            if not key: continue
            if key in seen: parent[find(i)] = find(seen[key])
            else: seen[key] = i
    work['split_group'] = [f'article_group_{int(work.source_row.iloc[find(i)])}' for i in range(len(work))]
    selected = work.loc[keep].sort_values('source_row').copy()
    selected['title_original'] = selected.title
    selected['summary_original'] = selected.summary
    selected['title'] = selected.title_clean
    selected['summary'] = selected.summary_clean
    selected.insert(0, 'training_row', np.arange(len(selected)))
    not_selected = work.loc[work.selection_reason.ne('selected')].copy()
    report = {'target_rows': int(target), 'selected_rows': len(selected),
              'eligible_nonoutlier_rows': int(eligible.sum()), 'not_selected_rows': len(not_selected),
              'selected_cluster_sizes': {str(k):int(v) for k,v in selected.cluster_id.value_counts().sort_index().items()},
              'selection': 'proportional_cluster_quotas_with_text_quality_and_centroid_distance_ranking',
              'labels': 'cluster IDs are pseudo-labels; use approved labels only after review',
              'split_warning': 'Group matching titles/URLs; also audit near-duplicate events before splitting.'}
    assert len(selected) == target and selected.source_row.is_unique
    return selected, not_selected, report
