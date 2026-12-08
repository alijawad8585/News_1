"""One-time path migration; original source bytes live in Docs/organization/originals."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
changed = []


def edit(relative, transform):
    path = ROOT / relative
    old = path.read_text(encoding='utf-8-sig')
    new = transform(old)
    if new != old:
        path.write_text(new, encoding='utf-8')
        changed.append(relative)


def scraper(text, legacy=False):
    levels = 2 if legacy else 1
    text = text.replace('import argparse\n', 'import argparse\nfrom pathlib import Path\n')
    text = text.replace('LINKS_FILE = "article_links_52k.csv"',
        'LINKS_FILE = str(Path(__file__).resolve().parents[1] / "Scraper_Data/links/article_links_52k.csv")')
    text = text.replace('LINKS_FILE = "article_links_50k.csv"',
        'LINKS_FILE = str(Path(__file__).resolve().parents[2] / "Scraper_Data/links/article_links_50k.csv")')
    text = text.replace('OUTPUT_FILE = "news_articles_52k.csv"',
        'OUTPUT_FILE = str(Path(__file__).resolve().parents[1] / "Scraper_Data/scrapped_data.csv")')
    text = text.replace('OUTPUT_FILE = "news_articles_61k.csv"',
        'OUTPUT_FILE = str(Path(__file__).resolve().parents[2] / "Scraper_Data/news_articles_61k.csv")')
    text = text.replace('args.links = "article_links_test.csv"',
        f'args.links = str(Path(__file__).resolve().parents[{levels}] / "Scraper_Data/links/article_links_test.csv")')
    text = text.replace('args.output = "news_articles_test.csv"',
        f'args.output = str(Path(__file__).resolve().parents[{levels}] / "Scraper_Data/news_articles_test.csv")')
    return text.replace('python news_pipeline.py', 'python Scraping/main.py')


edit('Scraping/main.py', scraper)
edit('Scraping/legacy/scrape.py', lambda s: scraper(s, True))
edit('Scraping/check.py', lambda s: s.replace('import csv', 'from pathlib import Path\nimport csv', 1)
     .replace('path = r"D:\\Ai_agent\\project\\news_articles_52k.csv"',
              'path = Path(__file__).resolve().parents[1] / "Scraper_Data/scrapped_data.csv"'))
edit('Data_Clean/main.py', lambda s: s.replace('BASE_DIR = Path(__file__).resolve().parent',
    'BASE_DIR = Path(__file__).resolve().parents[1]')
    .replace('BASE_DIR / "new_data.csv"', 'BASE_DIR / "Scraper_Data/intermediate/new_data.csv"')
    .replace('BASE_DIR / "clean_data.csv"', 'BASE_DIR / "Clean_Data/clean_data.csv"')
    .replace('py -3 cleaning.py', 'python -m Data_Clean.main')
    .replace('``clean_data.csv`` in the same folder.', '``Clean_Data/clean_data.csv`` in the project root.'))
edit('Preprocessing/split.py', lambda s: s.replace('    source = Path(config["source_csv"])',
    '    source = Path(config["source_csv"])\n    if not source.is_absolute():\n        source = ROOT / source'))
config_path = ROOT / 'Model/config.json'
config = json.loads(config_path.read_text(encoding='utf-8'))
config['source_csv'] = 'Cluster_Data/labeling_runs/runs/a6470c0d2d800ccd9e9c/cluster_data_pseudolabelled_english_only_13_clusters.csv'
config_path.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
changed.append('Model/config.json')

bootstrap = '''# Locate the organized project from its root or any notebook subfolder.
from pathlib import Path
import os
_start = Path(os.environ.get("NEWS_PROJECT_ROOT", Path.cwd())).resolve()
PROJECT_ROOT = next((p for p in (_start, *_start.parents)
                     if (p / "Scraper_Data").is_dir() and (p / "Clustering").is_dir()), _start)
'''


def notebook_paths(source):
    source = source.replace('Clustering_Experiments', 'Experiments/Clustering')
    source = source.replace('clustering_staging', 'Clustering/notebooks')
    source = source.replace('Smmary/news_with_summaries (1).csv', 'Processed_Data/summarized_data.csv')
    # Replace old absolute Path(...) expressions with root-relative expressions.
    source = re.sub(r'''Path\(r?["']D:[/\\]Ai_agent[/\\]project[/\\]([^"']+)["']\)''',
                    lambda m: 'PROJECT_ROOT / ' + repr(m.group(1).replace('\\', '/')), source)
    source = source.replace("ROOT = helper_dir.parent", "ROOT = PROJECT_ROOT")
    source = source.replace("ROOT=CSV_PATH.resolve().parent/'KMeans_V3'", "ROOT=PROJECT_ROOT/'Experiments/Clustering/kmeans_v3'")
    source = source.replace("Path(r'I:\\Ollama\\cluster_data (1).csv')", "PROJECT_ROOT/'Cluster_Data/imports/cluster_data_13_clusters.csv'")
    source = source.replace("r'D:\\Ai_agent\\project\\Clustering/notebooks\\cluster_label\\News_Cluster_Labelling_Groq'",
                            "str(PROJECT_ROOT/'Cluster_Data/labeling_runs')")
    source = source.replace('Path(r"D:\\hcache")', "PROJECT_ROOT/'Experiments/Clustering/hdbscan_research/cache/hierarchies'")
    return source


for path in sorted((ROOT / 'Clustering/notebooks').rglob('*.ipynb')):
    nb = json.loads(path.read_text(encoding='utf-8-sig'))
    modified = False
    for cell in nb['cells']:
        old = ''.join(cell.get('source', []))
        new = notebook_paths(old)
        if new != old:
            cell['source'] = new.splitlines(keepends=True)
            modified = True
    first = next(c for c in nb['cells'] if c['cell_type'] == 'code')
    first['source'] = (bootstrap + ''.join(first['source'])).splitlines(keepends=True)
    nb.setdefault('metadata', {})['organization_note'] = (
        'Paths updated on 2026-12-03. Preserved outputs are historical and were not regenerated.')
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    changed.append(path.relative_to(ROOT).as_posix())

edit('Clustering/notebooks/update_kmeans_notebook.py', lambda s: notebook_paths(s).replace(
    "paths = [Path.cwd()", "PROJECT_ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p/'Scraper_Data').is_dir())\npaths = [Path.cwd()"))
for name in ('count_non_english.py', 'filter_non_english_original.py', 'test_cluster_labels.py'):
    edit('Clustering/notebooks/cluster_label/' + name, lambda s: s.replace(
        "Path(r'I:\\Ollama\\News_Cluster_Labelling_Groq\\runs\\a6470c0d2d800ccd9e9c')",
        "Path(__file__).resolve().parents[3] / 'Cluster_Data/labeling_runs/runs/a6470c0d2d800ccd9e9c'").replace(
        "Path(r'I:\\Ollama\\cluster_data (1).csv')",
        "Path(__file__).resolve().parents[3] / 'Cluster_Data/imports/cluster_data_13_clusters.csv'"))

edit('Docs/TRAINING.md', lambda s: s.replace('training_phase/', './').replace(
    'Run these commands from `training_phase`:', 'Run these commands from the project root:').replace(
    'install `requirements.txt`', 'install `Model/requirements.txt`').replace(
    'This folder contains the supervised training stage only.', 'The `Model/` folder contains the supervised training stage.').replace(
    'It uses the reviewed,', 'It expects the reviewed,'))
settings_path = ROOT / '.vscode/settings.json'
settings = json.loads(settings_path.read_text(encoding='utf-8-sig'))
settings['python.defaultInterpreterPath'] = '${workspaceFolder}/.venv/Scripts/python.exe'
settings_path.write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')
changed.append('.vscode/settings.json')
(ROOT / 'Docs/organization/path_updates.json').write_text(json.dumps(changed, indent=2), encoding='utf-8')
print(f'Repaired paths in {len(changed)} source/configuration files; notebook outputs preserved.')
