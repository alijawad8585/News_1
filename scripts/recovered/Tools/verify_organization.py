"""Read-only verification of source syntax, preserved files, and local datasets."""
import ast
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'Docs/organization'
csv.field_size_limit(2**31 - 1)


def digest(path):
    with path.open('rb') as stream:
        # ``hashlib.file_digest`` was added in Python 3.11. Keep the
        # organization audit usable on the Python 3.9 environments that are
        # still common for this project.
        if hasattr(hashlib, 'file_digest'):
            return hashlib.file_digest(stream, 'sha256').hexdigest().upper()
        digest_value = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest_value.update(chunk)
        return digest_value.hexdigest().upper()


def dataset(path):
    counts = Counter()
    missing = Counter()
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        for row in reader:
            counts['rows'] += 1
            for field in columns:
                if not (row.get(field) or '').strip():
                    missing[field] += 1
            for field in ('status', 'summary_quality_status', 'review_status'):
                if field in row:
                    counts[field + ':' + str(row[field])] += 1
    return {'path': path.relative_to(ROOT).as_posix(), 'bytes': path.stat().st_size,
            'columns': columns, 'counts': dict(counts), 'missing_by_column': dict(missing)}


def main():
    manifest = json.loads((AUDIT / 'move_manifest.json').read_text(encoding='utf-8-sig'))
    modified = set(json.loads((AUDIT / 'path_updates.json').read_text()))
    issues, syntax, notebooks = [], [], []
    preserved = 0
    for entry in manifest:
        path = ROOT / entry['destination']
        rel = path.relative_to(ROOT).as_posix()
        original = AUDIT / 'originals' / entry['original']
        if not path.is_file():
            issues.append('Missing moved file: ' + rel)
            continue
        if rel not in modified:
            if digest(path) != entry['sha256']:
                issues.append('Unexpected content change: ' + rel)
            else:
                preserved += 1
        elif not original.is_file() or digest(original) != entry['sha256']:
            issues.append('Original backup mismatch: ' + rel)

    for folder in ('Scraping', 'Data_Clean', 'Preprocessing', 'Clustering', 'Model', 'Tools'):
        for path in (ROOT / folder).rglob('*.py'):
            try:
                ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
                syntax.append(path.relative_to(ROOT).as_posix())
            except SyntaxError as exc:
                issues.append(f'Syntax: {path.relative_to(ROOT)}:{exc.lineno}: {exc.msg}')
        for path in (ROOT / folder).rglob('*.ipynb'):
            nb = json.loads(path.read_text(encoding='utf-8-sig'))
            for index, cell in enumerate(nb['cells']):
                if cell['cell_type'] != 'code':
                    continue
                source = ''.join(cell['source'])
                # Colab magics are interpreted by IPython, not Python's AST.
                source = '\n'.join('pass' if line.lstrip().startswith(('%', '!')) else line for line in source.splitlines())
                try:
                    ast.parse(source)
                except SyntaxError as exc:
                    issues.append(f'Notebook syntax: {path.relative_to(ROOT)} cell {index}: {exc.msg}')
            notebooks.append(path.relative_to(ROOT).as_posix())

    inventories = []
    for name in ('Scraper_Data/scrapped_data.csv', 'Scraper_Data/intermediate/new_data.csv',
                 'Scraper_Data/intermediate/new_data_all_combined.csv', 'Clean_Data/clean_data.csv',
                 'Processed_Data/summarized_data.csv',
                 'Experiments/Clustering/kmeans/Processed_Data/processed_data.csv',
                 'Experiments/Clustering/kmeans/Cluster_Data/cluster_data.csv',
                 'Experiments/Clustering/dbscan/Cluster_Data/cluster_data.csv'):
        record = dataset(ROOT / name)
        inventories.append(record)
        print(f'{name}: {record["counts"]["rows"]:,} rows', flush=True)

    expected = {
        'Scraper_Data': ['scrapped_data.csv', 'summary.json'],
        'Clean_Data': ['clean_data.csv', 'summary.json'],
        'Processed_Data': ['processed_data.csv', 'summary.json'],
        'Cluster_Data': ['cluster_data.csv', 'summary.json'],
        'Train-Test_Data': ['train.csv', 'test.csv', 'val.csv', 'summary.json'],
        'Model_Result': ['train.log', 'test.log', 'test_report.txt', 'checkpoint', 'best_model.pt'],
        'Scraping': ['main.py', 'utils.py', 'feeds.py', 'selenium_scraper.py', 'request_scraper.py', 'config.json'],
        'Data_Clean': ['main.py', 'utils.py', 'config.json'],
        'Preprocessing': ['main.py', 'summarizer.py', 'features.py', 'split.py', 'config.json'],
        'Clustering': ['main.py', 'cluster.py', 'eval_cluster.py', 'label_cluster.py', 'utils.py', 'config.json'],
        'Model': ['main.py', 'model.py', 'dataset.py', 'eval.py', 'train.py', 'test.py'],
    }
    report = {'verified_on': '2026-12-03', 'moved_files': len(manifest),
              'unchanged_moved_files_verified': preserved, 'path_updated_files': sorted(modified),
              'python_syntax_passed': syntax, 'notebooks_checked': notebooks,
              'issues': issues, 'datasets': inventories,
              'required_folders_present': {name: (ROOT / name).is_dir() for name in expected},
              'missing_prd_files': [f'{folder}/{name}' for folder, names in expected.items()
                                    for name in names if not (ROOT / folder / name).exists()]}
    (AUDIT / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({key: report[key] for key in ('moved_files', 'unchanged_moved_files_verified', 'issues')}, indent=2))
    if issues:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
