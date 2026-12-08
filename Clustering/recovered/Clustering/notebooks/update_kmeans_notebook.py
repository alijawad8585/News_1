"""Revise the user's existing notebook; preserve a one-time original backup."""
import json
from pathlib import Path
from textwrap import dedent
p = Path(__file__).with_name('News_KMeans_Clustering.ipynb')
nb = json.loads(p.read_text(encoding='utf-8'))
backup = p.with_name('News_KMeans_Clustering.before_semantic_update.ipynb')
if not backup.exists(): backup.write_bytes(p.read_bytes())
def setcell(i, text):
    nb['cells'][i]['source'] = (dedent(text).strip() + '\n').splitlines(keepends=True)

setcell(0, '''
# News clustering: title + summary embeddings, K=10-15

Run top-to-bottom with the **Python (hf)** kernel. The original CSV remains unchanged.
Clean text, embed **title + summary only** with Sentence Transformers, compare all six K values,
audit outliers, and export **exactly 60,500 selected articles** if enough valid articles remain.
Never pad the data with duplicates. Every run has its own directory and a validated feature cache.

Roman Urdu: names, numbers, punctuation aur negation preserve karte hain. Cluster IDs pseudo-labels
hain, verified training labels nahi. Classifier training se pehle labels review karein aur related
news events ko same train/test group mein rakhein.
''')
setcell(1, '## 1. Environment\nRequired libraries are checked; install only missing packages. Keep news_semantic_helpers.py beside this notebook.')
setcell(2, '''
import importlib.util, subprocess, sys
packages = {'numpy':'numpy','pandas':'pandas','scipy':'scipy','sklearn':'scikit-learn',
 'matplotlib':'matplotlib','joblib':'joblib','requests':'requests','threadpoolctl':'threadpoolctl',
 'sentence_transformers':'sentence-transformers','psutil':'psutil'}
missing = [p for m,p in packages.items() if importlib.util.find_spec(m) is None]
if missing: subprocess.check_call([sys.executable,'-m','pip','install',*missing])
print('Environment ready:',sys.executable)
''')
setcell(3, '''
## 2. CPU budget
Use all available logical CPUs. Limit model copies according to free RAM and divide the thread
budget across workers. No nested full-CPU pools. Actual utilization varies; log worker PIDs and threads.
''')
setcell(4, '''
import os, sys, json, re, time, hashlib, platform
from pathlib import Path
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
PROJECT_ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p/'Scraper_Data').is_dir())
paths = [Path.cwd(),Path.cwd()/'Clustering/notebooks',PROJECT_ROOT / 'Clustering/notebooks']
helper_dir = next((p for p in paths if (p/'news_semantic_helpers.py').is_file()),None)
if helper_dir is None: raise FileNotFoundError('Keep news_semantic_helpers.py beside this notebook.')
sys.path.insert(0,str(helper_dir))
from news_semantic_helpers import (cpu_plan,prepare_articles,encode_articles,distance_outliers,
 evaluate as evaluate_features,fit_candidate,select_training_articles)
CPU_PLAN = cpu_plan()
THREADS = CPU_PLAN['logical_cpus']
for variable in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[variable] = str(THREADS)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn, scipy, joblib, requests, torch
from IPython.display import display
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from joblib import Parallel,delayed,parallel_config
from threadpoolctl import threadpool_limits,threadpool_info
torch.set_num_threads(THREADS)
try: torch.set_num_interop_threads(1)
except RuntimeError: pass
cpu_controller = threadpool_limits(limits=THREADS)
SEED = 42
rng = np.random.default_rng(SEED)
print('Python:',platform.python_version(),'| sklearn:',sklearn.__version__)
print('CPU plan:',json.dumps(CPU_PLAN,indent=2))
''')
setcell(5, '''
## 3. Paths and settings
Target is exactly 60,500 rows. If quality exclusions leave fewer, stop and report the shortfall.
K=10,11,12,13,14,15 use the same pilot and metric sample. Outputs are isolated per run.
''')
setcell(6, '''
from datetime import datetime
ALGORITHM = 'kmeans'
ROOT = PROJECT_ROOT
CSV_PATH = ROOT/'Processed_Data/summarized_data.csv'
RUN = ROOT/'Experiments/Clustering/kmeans_semantic'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
CACHE = ROOT/'Experiments/Clustering/semantic_embedding_cache'
CONFIG = {'algorithm':ALGORITHM,'seed':SEED,'expected_rows':64550,'target_rows':60500,
 'exclude_failed_quality':True,'deduplicate':True,'min_summary_words':12,
 'embedding_model':'sentence-transformers/all-MiniLM-L6-v2','embedding_batch_size':64,
 'embedding_chunk_rows':1024,'normalize_embeddings':True,'pilot_size':12000,'metric_sample':2000,
 'representatives_per_cluster':8,'threads':THREADS,'cpu_plan':CPU_PLAN,
 'k_values':list(range(10,16)),'k_override':None,'n_init':10,'outlier_mad_multiplier':3.5}
USE_LLM = False
APPROVE_PROMOTION = False
for folder in ['Processed_Data','Preprocessing','Cluster_Data','Clustering','figures']:
    (RUN/folder).mkdir(parents=True,exist_ok=True)
def save_json(path,data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def plot_save(name):
    plt.tight_layout(); plt.savefig(RUN/'figures'/name,dpi=160,bbox_inches='tight'); plt.show(); plt.close()
save_json(RUN/'Clustering/config.json',CONFIG)
print('Input:',CSV_PATH.resolve(),'Output:',RUN.resolve())
''')
setcell(9, '''
## 5. Text cleaning and duplicate audit
Decode HTML; remove markup, scripts, URLs, invisible characters and observed website boilerplate.
Reject failed, missing, broken-Unicode, too-short or nontext summaries. Remove exact text duplicates,
repeated long summaries and matching normalized titles of four or more words. Keep all exclusions
with source_row and reason. Preserve numbers, names, punctuation and stopwords for the transformer.
''')
setcell(10, '''
df,rejected = prepare_articles(raw,CONFIG)
rejected.to_csv(RUN/'Processed_Data/excluded_rows.csv',index=False)
if len(df)<CONFIG['target_rows']:
    raise ValueError(f"Only {len(df):,} valid unique articles remain; need {CONFIG['target_rows']:,}. Add genuine articles or revise target.")
print('Retained:',len(df),'| Excluded:',len(rejected))
display(rejected.exclusion_reason.value_counts().rename('rows').to_frame())
plt.hist(df.summary_clean.str.len(),bins=30); plt.xlabel('Clean summary characters'); plt.ylabel('Articles'); plot_save('summary_lengths.png')
''')
setcell(11, '''
## 6. Sentence Transformer embeddings on CPU
Combine cleaned title and summary; avoid repeating a title already at the start of its summary.
Long inputs use tokenizer-sized chunks with weighted pooling. Normalize float32 vectors to unit length.
Validate the cache against ordered text, model weights, pooling and library version.
[Sentence Transformers docs](https://www.sbert.net/examples/sentence_transformer/applications/computing-embeddings/README.html)
''')
setcell(12, '''
X_embeddings,embedding_info = encode_articles(df.model_text.tolist(),CONFIG,CACHE,CPU_PLAN)
if X_embeddings.ndim!=2 or len(X_embeddings)!=len(df): raise ValueError('Embedding alignment failed')
finite_vectors = np.isfinite(X_embeddings).all(axis=1)
valid_vectors = finite_vectors & (np.linalg.norm(np.nan_to_num(X_embeddings),axis=1)>1e-8)
print('Embedding matrix:',X_embeddings.shape)
print(json.dumps(embedding_info,indent=2))
''')
setcell(13,'## 7. Feature validation\nStop on invalid vectors before training selection. No fixed percentage of articles is labelled noise.')
setcell(14, '''
if not valid_vectors.all(): raise ValueError('Invalid embeddings: investigate before training')
X = np.ascontiguousarray(X_embeddings,dtype=np.float32)
assert len(X)==len(df) and np.allclose(np.linalg.norm(X,axis=1),1,atol=1e-4)
print('Embedding matrix:',X.shape,'| MB:',round(X.nbytes/1e6,2))
''')
src = ''.join(nb['cells'][16]['source'])
start = src.index('embedding_info =')
end = src.index('save_json(P /',start)
setcell(16,src[:start]+"embedding_info.update(normalize_embeddings=True,embedding_shape=list(X.shape))\n"+src[end:])
setcell(17, '''
## 9. Metrics and robust outlier rule
Cosine silhouette: higher is better. Davies-Bouldin: lower is better. Calinski-Harabasz: higher is better.
Choose K using unfiltered pilot scores on identical sample rows. Outlier threshold per cluster is
max(median + 3.5 scaled MAD, Q3 + 1.5 IQR). This is a heuristic flag, not proof of bad text.
Do not trim small clusters or force a fixed noise percentage.
''')
setcell(18, '''
def evaluate(X_eval,labels_eval):
    return evaluate_features(X_eval,labels_eval,CONFIG['metric_sample'],SEED)
pilot_ids = rng.choice(len(X),min(len(X),CONFIG['pilot_size']),replace=False)
Xp = X[pilot_ids]
print('Pilot rows:',len(Xp),'| full rows:',len(X))
''')
setcell(19, '''
## 10. Compare K=10-15
Compare cosine silhouette, cluster sizes, and agreement between random initializations (stability ARI).
Select highest unfiltered silhouette, with stability and Davies-Bouldin as tie breakers.
These metrics guide review; they do not measure topic accuracy against verified labels.
''')
setcell(20, '''
search_workers = min(len(CONFIG['k_values']),CPU_PLAN['embedding_workers'])
search_threads = max(1,THREADS//search_workers)
with parallel_config(backend='loky',n_jobs=search_workers,inner_max_num_threads=search_threads):
    experiments = Parallel(verbose=5)(delayed(fit_candidate)(Xp,k,CONFIG,search_threads) for k in CONFIG['k_values'])
trials = pd.DataFrame(experiments)
trials.to_csv(RUN/'Cluster_Data/parameter_experiments.csv',index=False)
display(trials)
valid = trials.dropna(subset=['silhouette'])
if CONFIG['k_override'] is not None:
    chosen_k = int(CONFIG['k_override'])
    if chosen_k not in CONFIG['k_values']: raise ValueError('k_override must be in 10-15')
elif len(valid):
    chosen_k = int(valid.sort_values(['silhouette','stability_ari','davies_bouldin'],ascending=[False,False,True]).iloc[0].k)
else: raise RuntimeError('No valid pilot clustering; inspect input and embeddings.')
plt.plot(trials.k,trials.inertia,'o-'); plt.xlabel('K'); plt.ylabel('Pilot inertia'); plot_save('elbow.png')
plt.plot(trials.k,trials.silhouette,'o-'); plt.xlabel('K'); plt.ylabel('Cosine silhouette'); plot_save('silhouette_vs_k.png')
print('Selected K:',chosen_k)
''')
setcell(21, '''
## 11. Full-data K-Means and outlier audit
Fit all valid embeddings. Save both raw assignments and reviewed IDs (-1 for outliers),
plus each cluster's threshold for future scoring. No outlier is silently added back to meet a row target.
''')
setcell(22, '''
start = time.perf_counter()
with threadpool_limits(limits=THREADS):
    final_model = KMeans(n_clusters=chosen_k,random_state=SEED,n_init=CONFIG['n_init'],algorithm='lloyd')
    raw_labels = final_model.fit_predict(X)
labels,centroid_distance,outlier_mask,distance_thresholds = distance_outliers(X,raw_labels,final_model.cluster_centers_,CONFIG['outlier_mad_multiplier'])
fit_seconds = time.perf_counter()-start
df['raw_cluster_id'] = raw_labels
df['centroid_distance'] = centroid_distance
df['review_outlier'] = outlier_mask
df['is_core'] = False
joblib.dump(final_model,RUN/'Clustering/kmeans.joblib')
final_params = {'k':chosen_k,'n_init':CONFIG['n_init'],'inertia':float(final_model.inertia_),
 'outlier_rule':'max(median + 3.5 scaled MAD, Q3 + 1.5 IQR)','distance_thresholds':distance_thresholds}
save_json(RUN/'Clustering/outlier_thresholds.json',final_params)
print('Full fit seconds:',round(fit_seconds,2),'| flagged outliers:',int(outlier_mask.sum()))
''')
setcell(23, '''
## 12. Metrics before/after filtering and PCA visualization
Show unfiltered metrics alongside retained coverage, so filtering does not hide difficult rows.
PCA is only for visualization; clustering uses every embedding dimension.
''')
setcell(24, '''
C = RUN/'Cluster_Data'
df['cluster_id'] = labels.astype(int)
metrics = evaluate(X,labels)
metrics.update(fit_seconds=float(fit_seconds),algorithm=ALGORITHM,final_parameters=final_params,
 total_rows=len(df),unfiltered_metrics=evaluate(X,raw_labels))
print(json.dumps(metrics,indent=2))
counts = df.cluster_id.value_counts().sort_index()
display(counts.rename('articles').to_frame())
counts.plot.bar(figsize=(12,4)); plt.ylabel('Articles'); plt.xlabel('Cluster ID (-1 = outlier)'); plot_save('cluster_sizes.png')
plot_ids = rng.choice(len(X),min(5000,len(X)),replace=False)
projection = PCA(n_components=2,random_state=SEED).fit_transform(X[plot_ids])
plt.figure(figsize=(10,6))
plt.scatter(projection[:,0],projection[:,1],c=labels[plot_ids],cmap='tab20',s=8,alpha=.6)
plt.xlabel('PCA 1'); plt.ylabel('PCA 2'); plt.title('Sampled embedding projection'); plot_save('cluster_projection.png')
assert metrics['clusters']==chosen_k
''')
setcell(26,''.join(nb['cells'][26]['source'])+'''
vectorizer = TfidfVectorizer(stop_words='english',ngram_range=(1,2),max_features=20000,min_df=5,max_df=.8)
terms_matrix = vectorizer.fit_transform(df.model_text)
terms = vectorizer.get_feature_names_out()
keywords = {}
for cid in profile.cluster_id:
    weights = np.asarray(terms_matrix[labels==cid].mean(axis=0)).ravel()
    keywords[int(cid)] = ', '.join(terms[np.argsort(weights)[-10:][::-1]])
profile['keywords'] = profile.cluster_id.map(keywords)
profile.to_csv(C/'cluster_profiles.csv',index=False)
display(profile[['cluster_id','cluster_size','keywords']])
''')
setcell(33, '''
## 17. Exactly 60,500 articles for training
Select valid non-outlier rows using proportional cluster quotas and within-cluster text quality and
distance ranks. This is a heuristic selection, not a guarantee of factual correctness. Removed rows
remain available for review. Never pad or silently restore failed data to reach the target.

`training_text_60500.csv`: cleaned title, summary, combined model_text, cluster IDs and provenance.
`training_embeddings_60500.npy`: same row order. Cluster IDs are pseudo-labels; human-approved labels
remain separate. Use `split_group` to keep identical titles/URLs together; also audit related events
with different titles before making train/validation/test splits.
''')
setcell(34, '''
selected,not_selected,selection_report = select_training_articles(df,CONFIG['target_rows'])
selected.to_csv(C/'training_text_60500.csv',index=False)
not_selected.to_csv(C/'not_selected_for_training.csv',index=False)
np.save(RUN/'Processed_Data/training_embeddings_60500.npy',X[selected.feature_row.to_numpy(dtype=int)])
save_json(C/'training_selection.json',selection_report)
assert len(selected)==60500 and selected.source_row.is_unique and not selected.review_outlier.any()
assert selected.cluster_id.nunique()==chosen_k
assert len(selected)+len(not_selected)+len(rejected)==len(raw)
save_json(RUN/'Clustering/runtime.json',{'cpu_plan':CPU_PLAN,'thread_pools':threadpool_info(),
 'embedding':embedding_info,'search_workers':search_workers,'search_threads':search_threads})
save_json(RUN.parent/'latest_run.json',{'run':str(RUN.resolve()),'input':str(CSV_PATH.resolve()),
 'selected_rows':len(selected),'selected_k':chosen_k})
print(json.dumps(selection_report,indent=2))
print('Training text:',C/'training_text_60500.csv')
print('Aligned embeddings:',RUN/'Processed_Data/training_embeddings_60500.npy')
print('Review labels before supervised training:',review_path)
''')
for cell in nb['cells']:
    if cell['cell_type']=='code': cell.update(outputs=[],execution_count=None)
    else: cell['source'] = [s.replace(' ? ',' - ') for s in cell['source']]
p.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
print('Updated',p)
