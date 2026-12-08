# Extracted code cells from drive_News_KMeans_V3_60500_Transformer.ipynb; preserve notebook as source of execution context.

import importlib.util, subprocess, sys
packages = {'numpy':'numpy','pandas':'pandas','sklearn':'scikit-learn','torch':'torch','sentence_transformers':'sentence-transformers','matplotlib':'matplotlib','joblib':'joblib','threadpoolctl':'threadpoolctl','psutil':'psutil'}
missing = [p for m,p in packages.items() if importlib.util.find_spec(m) is None]
if missing: subprocess.check_call([sys.executable,'-m','pip','install',*missing])

import os, re, html, json, hashlib, unicodedata, gc, platform
from pathlib import Path
from datetime import datetime
from urllib.parse import urlsplit
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np, pandas as pd, torch, joblib, psutil, matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from IPython.display import display
SEED=42
MIN_ROWS=60500
K_VALUES=[12,13,14,15]
MODEL_ID='sentence-transformers/all-MiniLM-L6-v2'
# For Colab Drive: uncommented to mount automatically
from google.colab import drive
drive.mount('/content/drive')
paths=[Path('/content/drive/MyDrive/news_with_summaries.csv'), Path('/content/drive/MyDrive/news_with_summaries (1).csv'), Path('news_with_summaries (1).csv'), Path('news_with_summaries.csv'), Path('/content/news_with_summaries.csv')]
CSV_PATH=next((p for p in paths if p.is_file()),paths[0])
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
THREADS=max(1,min(4,os.cpu_count() or 1))
torch.set_num_threads(THREADS)
BATCH_SIZE=64 if DEVICE=='cuda' else 16
CHUNK_ROWS=1024
PILOT_SIZE=18000
METRIC_SAMPLE=2500
MIN_CLUSTER_SHARE=.005
MIN_SUMMARY_WORDS=10
# If GPU OOM, batch is automatically halved. For CPU RAM pressure close other applications.
if not CSV_PATH.is_file(): raise FileNotFoundError(f'Edit CSV_PATH: {CSV_PATH}')
ROOT=CSV_PATH.resolve().parent/'KMeans_V3'
RUN=ROOT/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
P=RUN/'Processed_Data'; C=RUN/'Cluster_Data'; M=RUN/'Clustering'; F=RUN/'figures'
for p in [P,C,M,F,RUN/'Train-Test_Data',RUN/'Preprocessing']: p.mkdir(parents=True,exist_ok=True)
def save_json(path,obj): Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def save_plot(name):
    plt.tight_layout(); plt.savefig(F/name,dpi=150,bbox_inches='tight'); plt.show(); plt.close()
print('Input:', CSV_PATH, '\nOutput:', RUN, '\nDevice:', DEVICE, '| Free RAM GB:', round(psutil.virtual_memory().available/1024**3,2))
if DEVICE=='cuda': print(torch.cuda.get_device_name(0))

def clean_text(value):
    s=unicodedata.normalize('NFKC',html.unescape(str(value)))
    s=re.sub(r'<(script|style)\b[^>]*>.*?</\1>',' ',s,flags=re.I|re.S)
    s=re.sub(r'<[^>]+>|https?://\S+|www\.\S+',' ',s,flags=re.I)
    s=''.join(' ' if unicodedata.category(c) in {'Cc','Cf'} else c for c in s)
    return re.sub(r'\s+',' ',s).strip()
def strip_boilerplate(s):
    patterns=[r'(?:Use|Log in above or subscribe to) (?:the )?Daily Discussion\b.*?(?:[.!?](?:\s|$)|$)',r'The Daily Discussion is\b.*?(?:[.!?](?:\s|$)|$)',r"This week's Daily Discussion includes\b.*?(?:[.!?](?:\s|$)|$)",r'Use the weekly Newsquiz\b.*?(?:[.!?](?:\s|$)|$)']
    for pat in patterns: s=re.sub(pat,' ',s,flags=re.I)
    return re.sub(r'\s+',' ',s).strip()
def prepare(raw,min_words=10):
    d=raw.copy()
    d['title_clean']=d.title.fillna('').map(clean_text)
    d['summary_clean']=d.summary.fillna('').map(clean_text).map(strip_boilerplate)
    d['unicode_review']=d.title_clean.str.contains('\ufffd',regex=False)|d.summary_clean.str.contains('\ufffd',regex=False)
    reason=pd.Series('',index=d.index,dtype=object)
    def mark(mask,label): reason.loc[reason.eq('') & mask]=label
    placeholders={'','none','null','nan','n/a','undefined','no summary available'}
    mark(d.title_clean.str.casefold().isin(placeholders)|d.summary_clean.str.casefold().isin(placeholders),'missing_text')
    if 'summary_quality_status' in d: mark(d.summary_quality_status.fillna('').str.strip().str.lower().str.startswith('failed'),'failed_summary_quality')
    words=d.summary_clean.str.findall(r'\b\w+\b').str.len()
    alpha=d.summary_clean.map(lambda s:sum(c.isalpha() for c in s)/max(1,len(s)))
    mark((words<min_words)|(alpha<.45),'short_or_nontext_summary')
    e=d.loc[reason.eq('')]
    keys=e.title_clean.str.casefold()+'\x1f'+e.summary_clean.str.casefold()
    reason.loc[keys.index[keys.duplicated()]]='exact_title_summary_duplicate'
    rejected=d.loc[reason.ne('')].copy(); rejected['exclusion_reason']=reason.loc[rejected.index]
    d=d.loc[reason.eq('')].reset_index(drop=True)
    d['model_text']=[s if s.casefold().startswith(t.casefold()) else t.rstrip('.?! ')+'. '+s for t,s in zip(d.title_clean,d.summary_clean)]
    return d,rejected

cols=pd.read_csv(CSV_PATH,nrows=0,encoding='utf-8-sig').columns.tolist()
if not {'title','summary'}.issubset(cols): raise ValueError('CSV needs title and summary')
# Exclude huge raw content column: not a feature and not needed in export.
raw=pd.read_csv(CSV_PATH,usecols=[c for c in cols if c not in {'content','source_row'}],dtype=str,keep_default_na=False,encoding='utf-8-sig')
raw.insert(0,'source_row',np.arange(len(raw)))
df,rejected=prepare(raw,MIN_SUMMARY_WORDS)
N_RAW=len(raw); del raw; gc.collect()
rejected.to_csv(P/'excluded_rows.csv',index=False)
print('Original:',N_RAW,'| Clean:',len(df),'| Excluded:',len(rejected),'| Remaining removal budget:',len(df)-MIN_ROWS)
display(rejected.exclusion_reason.value_counts().to_frame('rows'))
if len(df)<MIN_ROWS: raise ValueError('Not enough usable rows after hard cleaning; inspect excluded_rows.csv. Do not pad.')
df['feature_row']=np.arange(len(df))
save_json(P/'summary.json',{'input_rows':N_RAW,'clean_rows':len(df),'hard_exclusions':len(rejected),'reasons':rejected.exclusion_reason.value_counts().to_dict()})

from sentence_transformers import SentenceTransformer
import sentence_transformers
encoder=SentenceTransformer(MODEL_ID,device=DEVICE)
tok=encoder.tokenizer
max_len=int(encoder.max_seq_length)
budget=max_len-tok.num_special_tokens_to_add(pair=False)
if budget<1: raise ValueError('Invalid tokenizer budget')
h=hashlib.sha256()
identity={'model':MODEL_ID,'version':sentence_transformers.__version__,'max_seq_length':max_len,'chunk_rows':CHUNK_ROWS,'pooling':'weighted_chunks_v3','device':DEVICE,'tokenizer':tok.__class__.__name__}
h.update(json.dumps(identity,sort_keys=True).encode())
h.update(json.dumps(tok.get_vocab(),sort_keys=True).encode())
for name,tensor in encoder.state_dict().items():
    h.update(name.encode()); h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
for s in df.model_text:
    b=s.encode(); h.update(len(b).to_bytes(8,'little')); h.update(b)
CACHE=ROOT/'embedding_cache'/h.hexdigest(); CACHE.mkdir(parents=True,exist_ok=True)
dim=int(encoder.get_sentence_embedding_dimension())
def encode_block(texts):
    pieces=[]; owners=[]; weights=[]
    for i,s in enumerate(texts):
        ids=tok.encode(s,add_special_tokens=False,truncation=False,verbose=False)
        for j in range(0,max(1,len(ids)),budget):
            part=ids[j:j+budget]
            pieces.append(s if len(ids)<=budget else tok.decode(part,skip_special_tokens=True))
            owners.append(i); weights.append(max(1,len(part)))
    batch=BATCH_SIZE
    while True:
        try:
            vec=encoder.encode(pieces,batch_size=batch,convert_to_numpy=True,normalize_embeddings=True,show_progress_bar=False)
            break
        except torch.cuda.OutOfMemoryError:
            if batch==1: raise
            torch.cuda.empty_cache(); batch=max(1,batch//2); print('Reducing batch to',batch)
    out=np.zeros((len(texts),dim),np.float32)
    np.add.at(out,owners,vec*np.asarray(weights,np.float32)[:,None])
    out/=np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-12)
    return out
def valid_block(a,rows): return a.shape==(rows,dim) and np.isfinite(a).all() and np.allclose(np.linalg.norm(a,axis=1),1,atol=1e-4)
# DiREDACTED_SECRET array reduces RAM pressure during embedding.
X=np.lib.format.open_memmap(P/'features_embeddings.npy',mode='w+',dtype=np.float32,shape=(len(df),dim))
for start in range(0,len(df),CHUNK_ROWS):
    end=min(start+CHUNK_ROWS,len(df)); path=CACHE/f'{start:07d}.npy'; block=None
    if path.exists():
        try:
            candidate=np.load(path,allow_pickle=False)
            if valid_block(candidate,end-start): block=candidate
        except (OSError,ValueError): pass
    if block is None:
        block=encode_block(df.model_text.iloc[start:end].tolist())
        if not valid_block(block,end-start): raise ValueError(f'Invalid embeddings at {start}')
        tmp=path.with_suffix('.tmp.npy'); np.save(tmp,block); tmp.replace(path)
    X[start:end]=block; X.flush()
    print(f'Embeddings {end:,}/{len(df):,}',flush=True)
save_json(P/'embedding_config.json',{**identity,'cache_key':CACHE.name,'shape':list(X.shape)})
del encoder; gc.collect()
if DEVICE=='cuda': torch.cuda.empty_cache()
df.to_csv(P/'processed_data.csv',index=False)
print('Feature matrix:',X.shape)

def metrics(features,labels,seed=42,sample=2500):
    ids=np.flatnonzero(np.asarray(labels)>=0)
    if len(ids)<3: return {'silhouette':None,'davies_bouldin':None,'calinski_harabasz':None}
    ix=np.random.default_rng(seed).choice(ids,min(sample,len(ids)),replace=False)
    y=np.asarray(labels)[ix]
    if not 2<=len(np.unique(y))<len(y): return {'silhouette':None,'davies_bouldin':None,'calinski_harabasz':None}
    with threadpool_limits(limits=THREADS):
        return {'silhouette':float(silhouette_score(features[ix],y,metric='cosine')),'davies_bouldin':float(davies_bouldin_score(features[ix],y)),'calinski_harabasz':float(calinski_harabasz_score(features[ix],y))}
def compare_k(X,ks,pilot_size,seed,min_share):
    pilot=np.random.default_rng(seed).choice(len(X),min(len(X),pilot_size),replace=False)
    xp=np.ascontiguousarray(X[pilot]); results=[]
    with threadpool_limits(limits=THREADS):
        for k in ks:
            a=KMeans(n_clusters=k,n_init=5,random_state=seed,algorithm='lloyd').fit(xp)
            b=KMeans(n_clusters=k,n_init=3,random_state=seed+1,algorithm='lloyd').fit(xp)
            y=a.predict(X); y2=b.predict(X); counts=np.bincount(y,minlength=k)
            result={'k':k,**metrics(X,y,seed,METRIC_SAMPLE),'stability_ari':float(adjusted_rand_score(y,y2)),'min_cluster_share':float(counts.min()/len(y)),'max_cluster_share':float(counts.max()/len(y)),'pilot_inertia':float(a.inertia_)}
            results.append(result); print(result,flush=True)
    trials=pd.DataFrame(results)
    eligible=trials.loc[(trials.min_cluster_share>=min_share)&trials.silhouette.notna()]
    if eligible.empty: return trials,None
    shortlist=eligible.loc[eligible.silhouette>=eligible.silhouette.max()-.01]
    chosen=int(shortlist.sort_values(['stability_ari','silhouette','davies_bouldin'],ascending=[False,False,True]).iloc[0].k)
    return trials,chosen
trials,k=compare_k(X,K_VALUES,PILOT_SIZE,SEED,MIN_CLUSTER_SHARE)
trials.to_csv(C/'parameter_experiments.csv',index=False); display(trials)
if k is None: raise RuntimeError('No K candidate passed minimum cluster share. Inspect parameter_experiments.csv; do not force balance.')
print('Selected K:',k)
plt.plot(trials.k,trials.silhouette,'o-'); plt.xticks(K_VALUES); plt.ylabel('Cosine silhouette'); plt.xlabel('K'); save_plot('k_comparison.png')

def noise_filter(distances,labels,min_rows,min_share):
    distances=np.asarray(distances); labels=np.asarray(labels,dtype=int)
    d=distances[np.arange(len(labels)),labels]
    # Closest alternative, even if centers tie.
    alt=distances.copy(); alt[np.arange(len(labels)),labels]=np.inf
    second=alt.min(axis=1); margin=(second-d)/np.maximum(second,1e-12)
    strict=np.zeros(len(labels),bool); moderate=np.zeros(len(labels),bool); risk=np.zeros(len(labels)); thresholds=[]
    for c in np.unique(labels):
        ix=np.flatnonzero(labels==c); v=d[ix]; m=margin[ix]
        med=float(np.median(v)); scale=max(float(1.4826*np.median(np.abs(v-med))),1e-6)
        q1,q3=np.quantile(v,[.25,.75]); low=float(np.quantile(m,.10)); z=(v-med)/scale
        far=max(med+3.5*scale,float(q3+1.5*(q3-q1)))
        extreme=max(med+5*scale,float(q3+3*(q3-q1)))
        strict[ix]=(v>extreme)|((v>far)&(m<=low))
        moderate[ix]=(~strict[ix])&(v>med+2.5*scale)&(m<=low)
        risk[ix]=np.maximum(z,0)+(1-np.clip(m,0,1))
        thresholds.append({'cluster_id':int(c),'median':med,'scaled_mad':scale,'far':far,'extreme':extreme,'low_margin':low})
    budget=len(labels)-min_rows; floor=max(1,int(np.ceil(min_share*len(labels))))
    remove=strict.copy(); counts=np.bincount(labels[~remove],minlength=int(labels.max())+1)
    feasible=int(strict.sum())<=budget and bool((counts[np.unique(labels)]>=floor).all())
    if feasible:
        removed_count=int(remove.sum())
        for i in np.argsort(-risk,kind='stable'):
            if not moderate[i]: continue
            if budget<=removed_count: break
            if counts[labels[i]]>floor: remove[i]=True; counts[labels[i]]-=1; removed_count+=1
    return {'remove':remove,'strict':strict,'moderate':moderate,'distance':d,'margin':margin,'risk':risk,'thresholds':thresholds,'feasible':feasible}
with threadpool_limits(limits=THREADS):
    model=KMeans(n_clusters=k,n_init=5,random_state=SEED,algorithm='lloyd').fit(X)
    raw_labels=model.labels_.copy(); distances=model.transform(X)
audit=noise_filter(distances,raw_labels,MIN_ROWS,MIN_CLUSTER_SHARE)
df['raw_cluster_id']=raw_labels; df['centroid_distance']=audit['distance']; df['relative_margin']=audit['margin']; df['noise_risk']=audit['risk']
df['strict_outlier']=audit['strict']; df['moderate_outlier']=audit['moderate']; df['excluded_noise']=audit['remove']
df['review_required']=(df.moderate_outlier & ~df.excluded_noise)|df.unicode_review
# Also send the most ambiguous 5% within each cluster to manual review (not automatic deletion).
cut=df.groupby('raw_cluster_id').relative_margin.transform(lambda s:s.quantile(.05))
df['review_required'] |= df.relative_margin.le(cut)
# Exact repeated summaries with different titles may be syndicated or boilerplate. Review rather than auto-delete.
df['review_required'] |= df.summary_clean.str.casefold().duplicated(keep=False)
df['cluster_id']=np.where(audit['remove'],-1,raw_labels)
df['exclusion_reason']=np.select([df.strict_outlier,df.excluded_noise],['strict_semantic_outlier','moderate_semantic_outlier'],default='')
df.loc[df.excluded_noise].to_csv(C/'noise_articles.csv',index=False)
df.to_csv(C/'all_assignments_audit.csv',index=False)
save_json(M/'outlier_thresholds.json',audit['thresholds'])
print('Strict:',int(audit['strict'].sum()),'| Moderate:',int(audit['moderate'].sum()),'| Removed:',int(audit['remove'].sum()),'| Remaining:',int((~audit['remove']).sum()))
if not audit['feasible']: raise RuntimeError('Strict outliers conflict with minimum rows or minimum cluster size. Review noise_articles.csv; no training export generated.')
kept=df.loc[~df.excluded_noise].copy()
assert len(kept)>=MIN_ROWS and kept.cluster_id.nunique()==k and kept.source_row.is_unique
assert len(kept)+int(df.excluded_noise.sum())+len(rejected)==N_RAW
joblib.dump(model,M/'kmeans.joblib')

quality=[]
for seed in [42,2027,2028]:
    quality.append({'seed':seed,'before':metrics(X,raw_labels,seed,METRIC_SAMPLE),'after':metrics(X,df.cluster_id.to_numpy(),seed,METRIC_SAMPLE)})
sizes=kept.cluster_id.value_counts().sort_index()
quality_summary={'input_rows':N_RAW,'clean_rows':len(df),'retained_rows':len(kept),'coverage_original':len(kept)/N_RAW,'hard_exclusions':len(rejected),'semantic_noise_rows':int(df.excluded_noise.sum()),'k':k,'cluster_sizes':{str(i):int(v) for i,v in sizes.items()},'review_required_rows':int(kept.review_required.sum()),'metrics':quality,'labels':'unverified_pseudo_labels'}
save_json(C/'summary.json',quality_summary)
print(json.dumps(quality_summary,indent=2))
if any(q['after']['silhouette'] is None or q['after']['silhouette']<=0 for q in quality): print('WARNING: weak/invalid separation; manual topic review essential.')
if any(q['after']['silhouette'] is not None and q['before']['silhouette'] is not None and q['after']['silhouette']<q['before']['silhouette']-.01 for q in quality): print('WARNING: filtered silhouette decreased; investigate before training.')
sizes.plot.bar(figsize=(10,4)); plt.ylabel('Retained articles'); plt.xlabel('Cluster ID'); save_plot('cluster_sizes.png')
ix=np.random.default_rng(SEED).choice(kept.feature_row.to_numpy(),min(5000,len(kept)),replace=False)
with threadpool_limits(limits=THREADS): proj=PCA(n_components=2,random_state=SEED).fit_transform(X[ix])
plt.figure(figsize=(10,6)); plt.scatter(proj[:,0],proj[:,1],c=df.cluster_id.to_numpy()[ix],s=7,alpha=.55,cmap='tab20'); plt.colorbar(label='Cluster ID'); plt.xlabel('PCA 1'); plt.ylabel('PCA 2'); save_plot('pca_clusters.png')
plt.hist(kept.relative_margin,bins=40); plt.xlabel('Relative centroid margin'); plt.ylabel('Articles'); save_plot('margin_distribution.png')

texts=kept.model_text.tolist()
vectorizer=TfidfVectorizer(stop_words='english',ngram_range=(1,2),max_features=25000,min_df=3,dtype=np.float32)
T=vectorizer.fit_transform(texts); terms=vectorizer.get_feature_names_out(); profiles=[]; reps=[]
for c in sorted(kept.cluster_id.unique()):
    mask=kept.cluster_id.to_numpy()==c; g=kept.loc[mask]
    # Distinctive terms relative to corpus-wide mean.
    w=np.asarray(T[mask].mean(axis=0)).ravel()-np.asarray(T.mean(axis=0)).ravel()
    keywords=', '.join(terms[np.argsort(-w)[:12]])
    central=g.nsmallest(10,'centroid_distance'); rest=g.drop(central.index)
    boundary=rest.nsmallest(10,'relative_margin'); rest=rest.drop(boundary.index)
    random=rest.sample(n=min(10,len(rest)),random_state=SEED+int(c))
    for tag,group in [('central',central),('boundary',boundary),('random',random)]:
        reps.append(group[['source_row','cluster_id','title_clean','summary_clean','relative_margin','review_required']].assign(sample_type=tag))
    profiles.append({'cluster_id':int(c),'cluster_size':len(g),'keywords':keywords,'median_margin':float(g.relative_margin.median()),'review_required_rows':int(g.review_required.sum()),'representative_titles':' | '.join(central.title_clean.head(3))})
profile=pd.DataFrame(profiles); representative=pd.concat(reps,ignore_index=True)
profile.to_csv(C/'cluster_profiles.csv',index=False); representative.to_csv(C/'representative_articles.csv',index=False)
signature=hashlib.sha256(pd.util.hash_pandas_object(kept[['source_row','model_text','cluster_id']],index=False).to_numpy().tobytes()).hexdigest()
queue_path=C/'row_review_queue.csv'
if not queue_path.exists():
    kept.loc[kept.review_required,['source_row','cluster_id','title_clean','summary_clean','relative_margin','unicode_review']].assign(row_review='pending',assignment_signature=signature).to_csv(queue_path,index=False)
review_path=C/'cluster_label_review.csv'
if not review_path.exists(): profile.assign(approved_label='',review_status='pending',assignment_signature=signature).to_csv(review_path,index=False)
display(profile)

def make_groups(frame):
    parent=list(range(len(frame)))
    def root(i):
        while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
        return i
    def canonical_url(s):
        try:
            u=urlsplit(str(s)); return (u.netloc.lower()+u.path.rstrip('/')+('?' + u.query if u.query else '')) if u.netloc else ''
        except ValueError: return ''
    keys=[frame.title_clean.map(lambda x:re.sub(r'[^\w\s]','',x.casefold()).strip()),frame.summary_clean.str.casefold()]
    if 'link' in frame: keys.append(frame.link.map(canonical_url))
    for seq in keys:
        seen={}
        for i,key in enumerate(seq):
            if not key: continue
            if key in seen: parent[root(i)]=root(seen[key])
            else: seen[key]=i
    return [f'group_{int(frame.source_row.iloc[root(i)])}' for i in range(len(frame))]
kept=kept.sort_values('source_row').reset_index(drop=True)
kept['split_group']=make_groups(kept)
kept['pseudo_label']=kept.cluster_id
kept['label_status']='unverified'
kept['title_original']=kept.title; kept['summary_original']=kept.summary
kept['title']=kept.title_clean; kept['summary']=kept.summary_clean
kept['training_row']=np.arange(len(kept))
kept.to_csv(C/'cluster_data.csv',index=False)
kept.to_csv(C/'transformer_pseudolabel_candidates.csv',index=False)
# Export aligned features in chunks without copying the whole matrix.
Y=np.lib.format.open_memmap(P/'retained_embeddings.npy',mode='w+',dtype=np.float32,shape=(len(kept),X.shape[1]))
for start in range(0,len(kept),1024):
    end=min(start+1024,len(kept)); Y[start:end]=X[kept.feature_row.iloc[start:end].to_numpy()]
Y.flush(); del Y
save_json(RUN/'Preprocessing'/'summary.json',quality_summary)
save_json(ROOT/'latest_run.json',{'run':str(RUN),'retained_rows':len(kept),'k':k,'status':'pseudo_labels_pending_review'})
print('PASS: row count and K constraints. Semantic accuracy still unverified.')
print('Candidates:',C/'transformer_pseudolabel_candidates.csv')
print('Review:',review_path,C/'row_review_queue.csv')

EXPORT_APPROVED=False
if EXPORT_APPROVED:
    review=pd.read_csv(review_path,keep_default_na=False)
    review['approved_label']=review.approved_label.str.strip()
    if review.cluster_id.duplicated().any() or set(review.cluster_id)!=set(kept.cluster_id) or set(review.assignment_signature)!={signature}: raise ValueError('Stale or invalid cluster review')
    if not review.review_status.str.strip().str.lower().eq('approved').all() or review.approved_label.eq('').any() or review.approved_label.str.casefold().duplicated().any(): raise ValueError('Approve all clusters with distinct nonempty topic names')
    queue=pd.read_csv(C/'row_review_queue.csv',keep_default_na=False)
    if (len(queue) and set(queue.assignment_signature)!={signature}) or queue.source_row.duplicated().any() or set(queue.source_row)!=set(kept.loc[kept.review_required,'source_row']): raise ValueError('Row review IDs mismatch')
    queue['row_review']=queue.row_review.str.strip().str.lower()
    if not queue.row_review.isin(['approved','rejected']).all(): raise ValueError('Finish row review first')
    approved=kept.loc[~kept.source_row.isin(queue.loc[queue.row_review.eq('rejected'),'source_row'])].copy().reset_index(drop=True)
    if len(approved)<MIN_ROWS or approved.cluster_id.nunique()!=k: raise ValueError('Approved set does not meet retention or K requirement; acquire/review additional genuine articles')
    approved['topic_label']=approved.cluster_id.map(review.set_index('cluster_id').approved_label)
    approved['label_id']=approved.cluster_id.astype(int)
    approved['label_status']='cluster_approved_with_flagged_row_review'
    cv=StratifiedGroupKFold(n_splits=10,shuffle=True,random_state=SEED)
    folds=list(cv.split(approved,approved.label_id,approved.split_group))
    test=folds[0][1]; val=folds[1][1]; train=np.setdiff1d(np.arange(len(approved)),np.r_[test,val])
    parts={'train':approved.iloc[train],'validation':approved.iloc[val],'test':approved.iloc[test]}
    groups=[set(p.split_group) for p in parts.values()]
    assert not (groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
    if any(p.label_id.nunique()!=k for p in parts.values()): raise ValueError('One split lacks a class; inspect group distribution')
    assert sum(map(len,parts.values()))==len(approved)
    for name,part in parts.items(): part[['source_row','title','summary','model_text','topic_label','label_id','split_group','label_status']].to_csv(RUN/'Train-Test_Data'/f'{name}.csv',index=False)
    save_json(RUN/'Train-Test_Data'/'label_map.json',{str(int(i)):s for i,s in zip(review.cluster_id,review.approved_label)})
    save_json(RUN/'Train-Test_Data'/'summary.json',{'sizes':{name:len(p) for name,p in parts.items()},'class_counts':{name:{str(i):int(v) for i,v in p.label_id.value_counts().items()} for name,p in parts.items()},'warning':'Corpus-derived labels; not independent gold test set.'})
    print({name:len(p) for name,p in parts.items()})
else: print('Approval required before supervised training export.')
