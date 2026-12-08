# Extracted code cells from drive_News_Project_Organiser_Colab_1.ipynb; preserve notebook as source of execution context.

"""Copy-only Colab organiser for the News Article Processing PRD."""
from pathlib import Path
import os, re, json, shutil, hashlib
from collections import Counter, defaultdict
from datetime import datetime, timezone

# ==================== SETTINGS ====================
DRY_RUN = False                  # True = scan/report to screen, no output files
SCAN_LOCAL = True                # Also scan the current /content runtime
V2_INCLUDE_WEIGHTS = False       # Optional: keep model weights in v2
EXTRA_PROJECT_ROOTS = []         # Add exact paths of missed project folders here
# Example: EXTRA_PROJECT_ROOTS = ['/content/drive/MyDrive/my_experiment']
EXTRA_PROJECT_FILES = []         # Add exact paths of missed individual files
# ==================================================

STAGES = ['Scraper_Data', 'Clean_Data', 'Processed_Data', 'Cluster_Data',
          'Train-Test_Data', 'Model_Result', 'Scraping', 'Data_Clean',
          'Preprocessing', 'Clustering', 'Model', 'Documentation', 'Other_Project_Files']
REQUIRED = {
    'Scraper_Data': ['scrapped_data.csv', 'summary.json'],
    'Clean_Data': ['clean_data.csv', 'summary.json'],
    'Processed_Data': ['processed_data.csv', 'summary.json'],
    'Cluster_Data': ['cluster_data.csv', 'summary.json'],
    'Train-Test_Data': ['train.csv', 'test.csv', 'val.csv', 'summary.json'],
    'Model_Result': ['train.log', 'test.log', 'test_report.txt', 'best_model.pt'],
    'Scraping': ['main.py', 'utils.py', 'feeds.py', 'selenium_scraper.py', 'request_scraper.py', 'config.json'],
    'Data_Clean': ['main.py', 'utils.py', 'config.json'],
    'Preprocessing': ['main.py', 'summarizer.py', 'features.py', 'split.py', 'config.json'],
    'Clustering': ['main.py', 'cluster.py', 'eval_cluster.py', 'label_cluster.py', 'utils.py', 'config.json'],
    'Model': ['main.py', 'model.py', 'dataset.py', 'eval.py', 'train.py', 'test.py'],
}
CODE = {'.py','.ipynb','.sh','.r','.sql','.js','.ts','.toml','.yaml','.yml'}
WEIGHTS = {'.pt','.pth','.safetensors','.ckpt','.bin','.onnx','.h5','.keras','.gguf'}
DATA = {'.csv','.tsv','.parquet','.feather','.arrow','.npy','.npz','.pkl','.pickle','.jsonl','.ndjson','.sqlite','.db','.xlsx','.xls','.hdf5'}
V2_EXT = CODE | {'.json','.txt','.md','.rst','.log','.png','.jpg','.jpeg','.svg','.webp','.pdf','.docx','.pptx','.html','.htm','.tex','.ini','.cfg','.bib'}
SKIP_DIR = {'.git','__pycache__','.ipynb_checkpoints','.cache','node_modules','site-packages','venv','.venv','env','.config','.ssh','.aws','.gnupg','.local','sample_data','.Trash','.shortcut-targets-by-id'}
SECRET = re.compile(r'(^|[._-])(secret[s]?|credential[s]?|password[s]?|api[_-]?key[s]?|access[_-]?token|service[_-]?account)([._-]|$)', re.I)
# Strong names from this news pipeline and its known experiments.
PROJECT = re.compile(r'news[ _.-]*(article|classification|classifier|categor|cluster|dataset|deberta|bert|bge|with[ _.-]*summar|scrap|process|clean|summar|label)|'
                     r'(cleaned|scraped|scrapped|labeled|labelled|processed)[ _.-]*news|'
                     r'hdbscan[ _.-]*colab[ _.-]*t4|news[ _.-]*bge[ _.-]*t4|kmeans[ _.-]*v5[ _.-]*bge[ _.-]*only|'
                     r'news[ _.-]*deberta[ _.-]*english[ _.-]*12[ _.-]*classes', re.I)
STAGE_NAMES = {s.casefold().replace('-','_'): s for s in STAGES[:11]}
ALIASES = {
    'Scraper_Data': {'scraped_data.csv':'scrapped_data.csv','raw_news.csv':'scrapped_data.csv'},
    'Clean_Data': {'cleaned_news_dataset_64550.csv':'clean_data.csv','cleaned_data.csv':'clean_data.csv'},
    'Train-Test_Data': {'validation.csv':'val.csv','valid.csv':'val.csv'},
}

def norm(s):
    return s.casefold().replace('-', '_').replace(' ', '_')

def secret_name(p):
    n = p.name.lower()
    return n == '.env' or n.startswith('.env.') or bool(SECRET.search(n)) or p.suffix.lower() in {'.pem','.key','.p12','.pfx'} or n in {'id_rsa','id_ed25519','kaggle.json','token.json','client_secret.json'}

def inside(p, root):
    return p == root or root in p.parents

def stage_for(rel, trusted):
    n = rel.name.lower()
    dirs = list(rel.parts[:-1])
    parents = '/'.join(dirs).lower()
    s = rel.suffix.lower()
    is_code = s in CODE
    if s in {'.docx','.pdf','.pptx'} and re.search(r'prd|requirement|project_report|presentation', n):
        return 'Documentation'
    if any(re.search(r'checkpoint|best_model|trainer_output|training_output', x, re.I) for x in dirs):
        return 'Model_Result'
    # Explicit PRD folder names take priority, preserving stage context.
    for part in reversed(dirs):
        stage = STAGE_NAMES.get(norm(part))
        if stage:
            return stage
    if any(re.search(r'checkpoint|best_model|model_result|trainer_output|training_output', x, re.I) for x in dirs):
        return 'Model_Result'
    if s in WEIGHTS or re.search(r'confusion_matrix|classification_report|test_report|train\.log|test\.log|training_history|eval_results|trainer_state|learning_curve|loss_curve|accuracy_curve|best_model', n):
        return 'Model_Result'
    if re.search(r'^(train|test|val|valid|validation)([_.-]|$)', n) and s in DATA:
        return 'Train-Test_Data'
    if re.search(r'cluster|hdbscan|dbscan|kmeans|silhouette|davies|phase3|semantic_overlap|remaining_noise|centroid|labeling|labelling', n):
        return 'Clustering' if is_code else 'Cluster_Data'
    if re.search(r'clean|dedup', n):
        return 'Data_Clean' if is_code else 'Clean_Data'
    if re.search(r'scrap|rss|feed|raw_news', n):
        return 'Scraping' if is_code else 'Scraper_Data'
    if re.search(r'summariz|summaris|with_summaries|embedding|feature|vector|processed_data|tokeniz|preprocess', n):
        return 'Preprocessing' if is_code else 'Processed_Data'
    if re.search(r'deberta|classifier|classification|fine.?tun|training|inference|^model\.|^train\.|^test\.|^eval\.|^dataset\.', n):
        return 'Model' if is_code else 'Model_Result'
    if re.search(r'kmeans|hdbscan|dbscan|cluster', parents):
        return 'Clustering' if is_code else 'Cluster_Data'
    if re.search(r'deberta|classifier|classification|training|fine.?tun', parents):
        return 'Model' if is_code else 'Model_Result'
    if re.search(r'clean|dedup', parents):
        return 'Data_Clean' if is_code else 'Clean_Data'
    if re.search(r'scrap|rss', parents):
        return 'Scraping' if is_code else 'Scraper_Data'
    if re.search(r'summar|embedding|feature|preprocess', parents):
        return 'Preprocessing' if is_code else 'Processed_Data'
    if s in {'.pdf','.docx','.md','.pptx','.tex'} or 'readme' in n:
        return 'Documentation'
    return 'Other_Project_Files'

def v2_allowed(p, stage):
    s, n = p.suffix.lower(), p.name.lower()
    if s in WEIGHTS:
        return V2_INCLUDE_WEIGHTS and stage == 'Model_Result'
    if s in DATA or s not in V2_EXT:
        return False
    if s in {'.json','.txt','.html','.htm'} and re.search(r'(^|[_-])(dataset|raw_data|article_data|articles|predictions|samples|records|embeddings|train_data|test_data|val_data)([_.-]|$)', n) and not re.search(r'summary|report|metrics|config|stats|schema', n):
        return False
    return True

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def safe_copy(src, dest):
    """Never replace existing files. Reuse identical copies; version conflicts."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    base = dest
    i = 1
    before = src.stat()
    while True:
        if dest.exists() or dest.is_symlink():
            if not dest.is_symlink() and dest.is_file() and dest.stat().st_size == before.st_size and sha(src) == sha(dest):
                return dest, 'reused'
            dest = base.with_name(f'{base.stem}__copy{i}{base.suffix}')
            i += 1
            continue
        created = False
        try:
            with src.open('rb') as fi, dest.open('xb') as fo:
                created = True
                shutil.copyfileobj(fi, fo, length=8*1024*1024)
            after = src.stat()
            if dest.stat().st_size != before.st_size or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise IOError('Copy size mismatch or source changed during copy')
            return dest, 'copied'
        except FileExistsError:
            if not created:
                continue
            raise
        except Exception:
            if created:
                # Only remove the incomplete NEW output, never the source.
                dest.unlink(missing_ok=True)
            raise

def scan(roots, outputs, extra_roots, extra_files):
    found, review, errors, skipped = [], [], [], []
    for label, root in roots:
        if not root.is_dir():
            continue
        confirmed = set(extra_roots)
        def err(e): errors.append(str(e))
        for folder, dirs, names in os.walk(root, topdown=True, followlinks=False, onerror=err):
            folder = Path(folder)
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIR and not secret_name(folder/d)
                             and not (folder/d).is_symlink() and not any(inside(folder/d, o) for o in outputs)
                             and not (label == 'Runtime' and folder == root and d == 'drive'))
            # Also recognise an existing PRD-shaped project root.
            if len({norm(d) for d in dirs} & set(STAGE_NAMES)) >= 4:
                confirmed.add(folder)
            relfolder = folder.relative_to(root)
            trusted = bool(PROJECT.search(str(relfolder))) or any(inside(folder, c) for c in confirmed)
            for name in sorted(names):
                p = folder/name
                if p.is_symlink() or not p.is_file():
                    continue
                rel = p.relative_to(root)
                match = trusted or bool(PROJECT.search(name)) or p in extra_files
                if not match:
                    # Suggest ambiguous candidates, never copy them automatically.
                    if re.search(r'cluster|hdbscan|kmeans|deberta|news|scrap|summari|embedding|confusion_matrix', name, re.I) and not secret_name(p):
                        review.append(str(p))
                    continue
                if secret_name(p):
                    skipped.append(str(p))
                    continue
                try:
                    size = p.stat().st_size
                    stage = stage_for(rel, trusted)
                    found.append({'source': p, 'root': label, 'relative': rel, 'stage': stage, 'bytes': size, 'v2': v2_allowed(p, stage)})
                except OSError as e:
                    errors.append(f'{p}: {e}')
    return found, review, errors, skipped

def canonical_name(row):
    stage, name = row['stage'], row['source'].name.lower()
    if name in REQUIRED.get(stage, []): return name
    return ALIASES.get(stage, {}).get(name)

def run(drive_root, local_root=Path('/content')):
    drive_root, local_root = Path(drive_root), Path(local_root)
    p1, v2 = drive_root/'p1', drive_root/'v2'
    roots = [('Drive', drive_root)] + ([('Runtime', local_root)] if SCAN_LOCAL else [])
    extra_roots = {Path(x) for x in EXTRA_PROJECT_ROOTS}
    extra_files = {Path(x) for x in EXTRA_PROJECT_FILES}
    # Exclude both destinations, including existing previous copies.
    rows, review, errors, skipped = scan(roots, [p1,v2], extra_roots, extra_files)
    rows.sort(key=lambda r: (r['root'] != 'Drive', str(r['relative'])))
    candidates = defaultdict(list)
    for r in rows:
        c = canonical_name(r)
        if c: candidates[(r['stage'],c)].append(r)
    for r in rows:
        c = canonical_name(r)
        # Keep complete source hierarchy. Exact/alias canonical placement is only
        # used for unique candidates; don't guess the best experiment.
        r['dest'] = Path(r['stage'])/'Recovered'/r['root']/r['relative']
        r['canonical'] = Path(r['stage'])/c if c and len(candidates[(r['stage'],c)]) == 1 else None
    # Canonical copies are optional extra copies of standalone required files.
    total1 = sum(r['bytes']*(1+bool(r['canonical'])) for r in rows)
    total2 = sum(r['bytes']*(1+bool(r['canonical'])) for r in rows if r['v2'])
    print(f'Discovered {len(rows):,} files | {len(review):,} ambiguous candidates | {len(skipped):,} credential-like files skipped')
    print(f'Estimated maximum new copies: p1={total1/1024**3:.2f} GiB, v2={total2/1024**3:.2f} GiB (before reuse)')
    for stage, count in sorted(Counter(r['stage'] for r in rows).items()): print(f'  {stage:23} {count:>6,}')
    if errors: print(f'Scan warnings: {len(errors)}')
    if DRY_RUN:
        for r in rows[:30]: print(r['source'], '->', r['dest'])
        for p in review[:30]: print('REVIEW:', p)
        print('Dry run: no output files created.'); return
    if not rows:
        print('No matching files. Add project roots or individual paths in SETTINGS and rerun.'); return
    # Do not modify a pre-existing unrelated p1/v2 folder. A marker allows safe reruns.
    for dest in (p1,v2):
        if dest.is_symlink() or (dest.exists() and not dest.is_dir()):
            raise RuntimeError(f'Unsafe output path: {dest}')
        if dest.exists() and any(dest.iterdir()) and not (dest/'_Organisation_Report'/'.news_organiser').is_file():
            raise RuntimeError(f'Existing non-empty folder is not owned by this organiser: {dest}. Back up to a different destination or choose a fresh location.')
    # Refuse symlinked output roots or nested output symlinks (avoid writing elsewhere).
    for dest in (p1,v2):
        if dest.is_symlink(): raise RuntimeError(f'Unsafe output symlink: {dest}')
        if dest.exists():
            for folder, dirs, files in os.walk(dest, followlinks=False):
                if any((Path(folder)/x).is_symlink() for x in dirs+files):
                    raise RuntimeError(f'Existing output contains a symlink: {folder}')
        (dest/'_Organisation_Report').mkdir(parents=True, exist_ok=True)
        marker=dest/'_Organisation_Report'/'.news_organiser'
        if not marker.exists():
            with marker.open('x') as f: f.write('News project organiser output; safe copy-only reruns.')
        for stage in STAGES: (dest/stage).mkdir(parents=True, exist_ok=True)
        (dest/'Model_Result'/'checkpoint').mkdir(exist_ok=True)
    manifest = []
    for i,r in enumerate(rows,1):
        src = r['source']
        item = {'source':str(src),'stage':r['stage'],'bytes':r['bytes'],'v2_eligible':r['v2']}
        try:
            copied, status = safe_copy(src,p1/r['dest'])
            item.update(p1=str(copied.relative_to(p1)),p1_status=status)
            if r['canonical']:
                try:
                    cp, cs = safe_copy(copied,p1/r['canonical']); item.update(p1_canonical=str(cp.relative_to(p1)),p1_canonical_status=cs)
                except Exception as e: item['p1_canonical_error']=str(e)
            if r['v2']:
                try:
                    cp, cs = safe_copy(copied,v2/r['dest']); item.update(v2=str(cp.relative_to(v2)),v2_status=cs)
                    if r['canonical']:
                        cp, cs = safe_copy(copied,v2/r['canonical']); item.update(v2_canonical=str(cp.relative_to(v2)),v2_canonical_status=cs)
                except Exception as e: item['v2_error']=str(e)
            else: item['v2_status']='excluded_by_policy'
        except Exception as e:
            item['p1_error']=str(e)
        manifest.append(item)
        if i % 25 == 0 or i == len(rows): print(f'Processed {i:,}/{len(rows):,}',flush=True)
    missing = [f'{stage}/{name}' for stage,names in REQUIRED.items() for name in names if not (p1/stage/name).is_file()]
    conflicts = {f'{stage}/{name}':[str(r['source']) for r in rs] for (stage,name),rs in candidates.items() if len(rs)>1}
    csv_v2 = [str(f) for f in v2.rglob('*') if f.is_file() and f.suffix.lower()=='.csv']
    report = {'discovered_files':len(rows),'p1_success':sum('p1' in m for m in manifest),
              'v2_success':sum('v2' in m for m in manifest),'copy_errors':sum(any(k.endswith('_error') for k in m) for m in manifest),
              'p1_missing_canonical_files':missing,'ambiguous_canonical_candidates':conflicts,'unassigned_review_candidates':review,
              'credential_like_files_skipped':skipped,'scan_errors':errors,'existing_or_unexpected_csv_in_v2':csv_v2,
              'notes':['No original file moved, renamed, or deleted.','Existing copies reused if SHA-256 matches; conflicting copies get new names.',
                       'New copies verified by size and source stability, not full checksum.','Recovered contains original relative paths; canonical unique files are additional copies.',
                       'No secret-content scanning; review before sharing.','V2 excludes CSV files, archives and most dataset formats; notebooks or JSON may contain embedded data.',
                       'No source code paths rewritten, and no experiments rerun.']}
    tag=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    for dest in (p1,v2):
        d=dest/'_Organisation_Report'; d.mkdir(exist_ok=True)
        with (d/f'summary_{tag}.json').open('x',encoding='utf-8') as f: json.dump(report,f,indent=2,ensure_ascii=False)
        with (d/f'manifest_{tag}.json').open('x',encoding='utf-8') as f: json.dump(manifest,f,indent=2,ensure_ascii=False)
        with (d/f'missing_required_files_{tag}.txt').open('x',encoding='utf-8') as f: f.write('\n'.join(missing) or 'All listed canonical files present (content not validated).')
        with (d/f'review_candidates_{tag}.txt').open('x',encoding='utf-8') as f: f.write('\n'.join(review) or 'No ambiguous candidates detected.')
    print('\nFINISHED |',p1,'|',v2)
    print(f"p1: {report['p1_success']:,}/{len(rows):,} files | v2: {report['v2_success']:,} files | errors: {report['copy_errors']}")
    print(f'Missing canonical files in p1: {len(missing)} | CSV files already/unexpectedly present in v2: {len(csv_v2)}')
    print('Read _Organisation_Report in each folder for exact paths, missing files and copy errors.')

if __name__ == '__main__':
    from google.colab import drive
    drive.mount('/content/drive')
    run(Path('/content/drive/MyDrive'))
