# Extracted code cells from drive_News_DeBERTa_V3_English_Only_Training_1.ipynb; preserve notebook as source of execution context.

%pip -q install transformers==4.55.4 "accelerate>=1.0,<2" "sentencepiece>=0.2,<0.3" "protobuf>=3.20" "scikit-learn>=1.3,<2" "pandas>=2.0,<3" "numpy>=1.24,<3" "matplotlib>=3.7,<4" safetensors

import os
import zipfile
import gdown

# Google Drive file ID from the provided URL
file_id = '1oHrSNUUZUUtOseuh0L4czMr5xGr2Cuhb'
output_zip = 'downloaded_data.zip'
output_dir = 'extracted_data'

# Download from Google Drive
gdown.download(f'https://drive.google.com/uc?id={file_id}', output_zip, quiet=False)

# Extract the ZIP file
if zipfile.is_zipfile(output_zip):
    with zipfile.ZipFile(output_zip, 'r') as zip_ref:
        zip_ref.extractall(output_dir)
    print(f"Extracted contents to: {output_dir}/")
    print("Files in extraction directory:", os.listdir(output_dir))
else:
    print("Downloaded file is not a valid zip archive.")

import pandas as pd
from pathlib import Path

# Find the CSV file inside the extracted directory
extracted_path = Path('extracted_data')
csv_files = list(extracted_path.glob('**/*.csv'))

if csv_files:
    csv_file_path = csv_files[0]
    print(f"Loading CSV file: {csv_file_path}")
    df_custom = pd.read_csv(csv_file_path)
    display(df_custom.head())
else:
    print("No CSV file found in the extracted directory.")

from google.colab import drive
from pathlib import Path
import json, hashlib, re, unicodedata, math
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from IPython.display import display
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             classification_report, ConfusionMatrixDisplay)
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          Trainer, TrainingArguments, DataCollatorWithPadding, EarlyStoppingCallback, set_seed)
from transformers.trainer_utils import get_last_checkpoint

drive.mount('/content/drive')
assert torch.cuda.is_available(), 'Select Runtime → Change runtime type → GPU.'
assert tuple(map(int,torch.__version__.split('+')[0].split('.')[:2])) >= (2,6), 'PyTorch >=2.6 required for checkpoint resume.'
print('GPU:', torch.cuda.get_device_name(0))
print('VRAM GiB:', round(torch.cuda.get_device_properties(0).total_memory/2**30,2))

CFG = {
    'model_name': 'microsoft/deberta-v3-base',
    'expected_classes': 12, 'minimum_source_rows': 60500,
    'seed': 42, 'max_length': 256, 'epochs': 3,
    'train_batch_size': 8, 'eval_batch_size': 16,
    'gradient_accumulation_steps': 4, 'learning_rate': 2e-5,
    'weight_decay': 0.01, 'warmup_ratio': 0.06,
    'label_smoothing_factor': 0.05, 'early_stopping_patience': 3,
    'save_steps': 500, 'fp16': True, 'gradient_checkpointing': True,
}
ALLOW_PSEUDOLABELS = True  # experimental baseline only
INCLUDE_FLAGGED = False
REQUIRE_MINIMUM_ENGLISH_ROWS = False  # True = stop if English source has fewer than 60,500
# OPTION A: specify your already filtered, English-only GROQ LABELLED file here.
ENGLISH_LABELLED_CSV = None  # e.g. Path('/content/drive/MyDrive/english_labelled.csv')
# OPTION B: reuse language audit and join to existing Groq labels automatically.
ENGLISH_AUDIT_CSV = Path('/content/drive/MyDrive/KMeans_V5_BGE_Only/runs/resume_c33078aa7ec778d1900c/Cluster_Data/Language_Audit/english_only_articles.csv')
SOURCE_DIR = Path('/content/drive/MyDrive/News_Cluster_Labelling_Groq/runs/a6470c0d2d800ccd9e9c')
BASE = Path('/content/drive/MyDrive/News_DeBERTa_English_Training')
if ENGLISH_LABELLED_CSV is not None:
    SOURCE = Path(ENGLISH_LABELLED_CSV)
    AUDIT_SOURCE = None
else:
    SOURCE = next((SOURCE_DIR/n for n in ['cluster_data_labelled_reviewed_candidates.csv','cluster_data_pseudolabelled.csv'] if (SOURCE_DIR/n).is_file()),None)
    AUDIT_SOURCE = ENGLISH_AUDIT_CSV
if SOURCE is None or not SOURCE.is_file():
    raise FileNotFoundError('English labelled CSV or existing Groq label export missing. Edit ENGLISH_LABELLED_CSV or SOURCE_DIR.')
if AUDIT_SOURCE is not None and not AUDIT_SOURCE.is_file():
    raise FileNotFoundError('English-only audit CSV missing. Set ENGLISH_LABELLED_CSV to the already-filtered labelled CSV, or edit ENGLISH_AUDIT_CSV. No unfiltered fallback.')
print('Label source:',SOURCE,'\nEnglish audit:',AUDIT_SOURCE)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8'); tmp.replace(path)

def flags(col):
    s=col.astype(str).str.strip().str.casefold()
    if not s.isin(['true','false','1','0']).all(): raise ValueError('Unrecognised boolean values in '+str(col.name))
    return s.isin(['true','1'])

def norm(x):
    return ' '.join(re.sub(r'[^\w\s]',' ',unicodedata.normalize('NFKC',str(x)).casefold()).split())

def group_ids(df):
    # Union exact normalized title, summary and URL matches transitively.
    parent=list(range(len(df)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]; i=parent[i]
        return i
    for col in ['title','summary','link','news_url','url','split_group']:
        if col not in df: continue
        seen={}
        for i,x in enumerate(df[col].fillna('').astype(str)):
            key=x.strip() if col in ['link','news_url','url','split_group'] else norm(x)
            if not key: continue
            if key in seen: parent[find(i)]=find(seen[key])
            else: seen[key]=i
    return [find(i) for i in range(len(df))]

def read_english_labelled(source, audit_source):
    df=pd.read_csv(source,dtype={'article_id':str},low_memory=False)
    if 'article_id' not in df or df.article_id.isna().any() or not df.article_id.is_unique:
        raise ValueError('Use the Groq labelled CSV with unique article_id values.')
    if audit_source is None:
        if 'language_status' in df:
            df=df.loc[df.language_status.astype(str).str.upper().str.strip().eq('ENGLISH')].copy()
        else:
            print('Using explicitly supplied English-only CSV; language purity not independently checked.')
        return df
    audit=pd.read_csv(audit_source,dtype={'source_row':str,'article_id':str},low_memory=False)
    if 'language_status' in audit:
        audit=audit.loc[audit.language_status.astype(str).str.upper().str.strip().eq('ENGLISH')].copy()
    id_col=next((c for c in ['source_row','article_id'] if c in audit),None)
    if id_col is None or audit[id_col].isna().any() or not audit[id_col].is_unique:
        raise ValueError('English audit must contain unique stable source_row or article_id values.')
    # Groq article_id was created from source_row in the original labelling notebook.
    indexed=df.set_index('article_id',drop=False)
    ids=audit[id_col].astype(str).tolist()
    if not set(ids).issubset(indexed.index):
        raise ValueError('English audit contains unmatched IDs: check that both files originate from the same clustering run.')
    matched=indexed.loc[ids].reset_index(drop=True)
    audit=audit.reset_index(drop=True)
    for choices in [('title_clean','title'),('summary_clean','summary_body','summary'),('cluster_id',)]:
        col=next((c for c in choices if c in audit and c in matched),None)
        if col is None: raise ValueError('Missing shared identity column: '+str(choices))
        a=audit[col].fillna('').astype(str).str.strip(); b=matched[col].fillna('').astype(str).str.strip()
        if not a.equals(b): raise ValueError('English audit and label source differ in '+col+'; refusing unsafe join.')
    print('Verified English audit IDs and text:',len(matched),'/',len(df))
    return matched

def prepare(source, allow_pseudo, include_flagged):
    cfg=json.loads((ROOT/'config.json').read_text()); df=read_english_labelled(source,AUDIT_SOURCE)
    n=len(df)
    if n<cfg['minimum_source_rows']:
        message=f'English source contains {n:,} rows; target is {cfg["minimum_source_rows"]:,}.'
        if REQUIRE_MINIMUM_ENGLISH_ROWS: raise ValueError(message)
        print('WARNING:',message,'Proceeding without padding.')
    required={'article_id','cluster_id','cluster_label','reserved_human_audit','label_review_required','label_status'}
    if not required.issubset(df): raise ValueError(f'Missing columns: {required-set(df)}. Use Groq exported CSV, not raw clustering CSV.')
    if df.article_id.isna().any() or not df.article_id.is_unique: raise ValueError('Article ID missing or duplicated')
    if not allow_pseudo: raise ValueError('This export contains inherited labels. Use --allow-pseudolabels only for an explicitly provisional baseline.')
    # Prefer approved category names when present. Never use cluster_id as input feature.
    label_col='final_label_candidate' if 'final_label_candidate' in df else 'cluster_label'
    for target, candidates in [('title',['title_clean','title']),('summary',['summary_clean','summary_body','summary'])]:
        col=next((c for c in candidates if c in df),None)
        if col is None: raise ValueError(f'Missing {target}')
        df[target]=df[col].fillna('').astype(str).str.strip()
    df['label']=df[label_col].fillna('').astype(str).str.strip()
    labels=sorted(df.loc[df.label.ne('') & ~df.label.isin(['OTHER','UNSURE']),'label'].unique())
    if len(labels)!=cfg['expected_classes']: raise ValueError(f'Expected {cfg["expected_classes"]} category names, found {len(labels)}')
    mapping={v:i for i,v in enumerate(labels)}
    df['group_id']=group_ids(df)
    audit=flags(df.reserved_human_audit); flagged=flags(df.label_review_required)
    # Keep all exact-match groups touching reserved human audit outside baseline train/val/test.
    audit_groups=set(df.loc[audit,'group_id']); reserved=df.group_id.isin(audit_groups)
    usable=df.title.ne('') & df.summary.ne('') & df.label.isin(mapping)
    keep=usable & ~reserved & (~flagged if not include_flagged else True)
    eligible=df.loc[keep].copy().reset_index(drop=True)
    eligible['label_id']=eligible.label.map(mapping).astype(int)
    if set(eligible.label)!=set(labels): raise ValueError('A class disappeared after filtering')
    def holdout(frame, folds, seed):
        splitter=StratifiedGroupKFold(n_splits=folds,shuffle=True,random_state=seed)
        # Choose fold nearest target size and class proportions, not model scores.
        total=frame.label.value_counts(normalize=True).reindex(labels,fill_value=0)
        candidates=[]
        for a,b in splitter.split(frame,frame.label_id,frame.group_id):
            dist=frame.iloc[b].label.value_counts(normalize=True).reindex(labels,fill_value=0)
            if set(frame.iloc[a].label)==set(labels) and set(frame.iloc[b].label)==set(labels):
                candidates.append((abs(len(b)/len(frame)-1/folds)+(dist-total).abs().sum(),a,b))
        if not candidates: raise ValueError('No group-safe split covering all labels; inspect class/group distribution')
        _,a,b=min(candidates,key=lambda x:x[0]); return frame.iloc[a].copy(),frame.iloc[b].copy()
    rest,test=holdout(eligible,10,cfg['seed']); train,val=holdout(rest,9,cfg['seed']+1)
    splits={'train':train,'validation':val,'test':test}
    assert len(train)+len(val)+len(test)==len(eligible)
    assert not (set(train.group_id)&set(val.group_id) or set(train.group_id)&set(test.group_id) or set(val.group_id)&set(test.group_id))
    out=ROOT/'data/splits'; out.mkdir(parents=True,exist_ok=True)
    cols=['article_id','title','summary','label','label_id','group_id','label_status','cluster_id','label_review_required']
    for name,frame in splits.items(): frame[cols].to_csv(out/f'{name}.csv',index=False)
    # All excluded rows are retained in the source, with an audit of reasons.
    reasons=pd.DataFrame({'article_id':df.article_id,'reserved_audit_group':reserved,'invalid_text_or_label':~usable,'review_flagged':flagged,'included':keep})
    reasons.to_csv(ROOT/'reports/selection_audit.csv',index=False)
    report={'source':str(source),'source_sha256':sha(source),'source_rows':n,'english_filter_source':str(AUDIT_SOURCE) if AUDIT_SOURCE else 'user_supplied_english_file','english_audit_sha256':sha(AUDIT_SOURCE) if AUDIT_SOURCE else None,'eligible_rows':len(eligible),'reserved_audit_rows':int(audit.sum()),'excluded_audit_group_rows':int(reserved.sum()),'flagged_rows':int(flagged.sum()),'include_flagged':include_flagged,'label_to_id':mapping,'label_column':label_col,'label_quality':'provisional_pseudolabel_baseline','split_rows':{k:len(v) for k,v in splits.items()},'class_counts':{k:{str(a):int(b) for a,b in v.label.value_counts().items()} for k,v in splits.items()},'split_sha256':{k:sha(out/f'{k}.csv') for k in splits},'limitations':'Exact normalized title/summary/URL groups only. Near-duplicate event leakage and human ground-truth evaluation still need independent audit.'}
    save_json(ROOT/'reports/dataset_summary.json',report)
    print(json.dumps(report,indent=2,ensure_ascii=False)); print('Prepared data:',out)
    if len(eligible)<cfg['minimum_source_rows']: print('NOTE: eligible modelling rows below source dataset target; no padding or forced reinstatement.')
    return report


from importlib import metadata
from huggingface_hub import model_info
CFG['model_revision']=model_info(CFG['model_name']).sha
CFG['versions']={p:metadata.version(p) for p in ['torch','transformers','accelerate','sentencepiece','scikit-learn','numpy','pandas']}
identity={'version':'deberta-english-v1','english_audit_sha256':sha(AUDIT_SOURCE) if AUDIT_SOURCE else None,'require_minimum_english':REQUIRE_MINIMUM_ENGLISH_ROWS,'config':CFG,'source_sha256':sha(SOURCE),'allow_pseudo':ALLOW_PSEUDOLABELS,'include_flagged':INCLUDE_FLAGGED}
run_id=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
ROOT=BASE/'runs'/run_id
for name in ['data/splits','models/checkpoints','models/best_model','reports']:
    (ROOT/name).mkdir(parents=True,exist_ok=True)
save_json(ROOT/'config.json',CFG)
save_json(ROOT/'run_identity.json',identity)
print('Source:',SOURCE,'\nRun:',ROOT)
display(pd.DataFrame(CFG.items(),columns=['Parameter','Value']))

summary_path=ROOT/'reports/dataset_summary.json'
summary=json.loads(summary_path.read_text()) if summary_path.exists() else None
if summary is None or not all((ROOT/'data/splits'/f'{k}.csv').exists() and sha(ROOT/'data/splits'/f'{k}.csv')==v for k,v in summary['split_sha256'].items()):
    summary=prepare(SOURCE,ALLOW_PSEUDOLABELS,INCLUDE_FLAGGED)
else:
    print('Verified saved splits reused.')
frames={k:pd.read_csv(ROOT/'data/splits'/f'{k}.csv',dtype={'article_id':str},keep_default_na=False) for k in ['train','validation','test']}
labels=summary['label_to_id']; id2label={v:k for k,v in labels.items()}
assert not any(set(frames[a].group_id)&set(frames[b].group_id) for a,b in [('train','validation'),('train','test'),('validation','test')])
save_json(ROOT/'reports/label_mapping.json',labels)
display(pd.DataFrame({'split':list(frames),'articles':[len(v) for v in frames.values()]}))
counts=pd.DataFrame({k:v.label.value_counts() for k,v in frames.items()}).fillna(0).astype(int)
display(counts)
ax=counts.plot.barh(stacked=True,figsize=(11,7),color=['#2563eb','#14b8a6','#f59e0b']); ax.set(xlabel='Articles',ylabel='',title='Class distribution across splits'); plt.tight_layout(); plt.savefig(ROOT/'reports/split_distribution.png',dpi=160); plt.show(); plt.close()

class NewsDataset(torch.utils.data.Dataset):
    def __init__(self,frame,tokenizer,max_length):
        self.enc=tokenizer(frame.title.tolist(),frame.summary.tolist(),truncation=True,max_length=max_length,padding=False)
        self.labels=frame.label_id.tolist()
    def __len__(self): return len(self.labels)
    def __getitem__(self,i): return {**{k:v[i] for k,v in self.enc.items()},'labels':self.labels[i]}


set_seed(CFG['seed'])
tokenizer=AutoTokenizer.from_pretrained(CFG['model_name'],revision=CFG['model_revision'],use_fast=False)
model=AutoModelForSequenceClassification.from_pretrained(CFG['model_name'],revision=CFG['model_revision'],num_labels=len(labels),id2label=id2label,label2id=labels)
ds={k:NewsDataset(v,tokenizer,CFG['max_length']) for k,v in frames.items()}
print('Trainable parameters:',f'{sum(p.numel() for p in model.parameters() if p.requires_grad):,}')
print('Classes:',len(labels))
print('Token lengths (train, after truncation):',np.percentile([len(x) for x in ds['train'].enc['input_ids']],[50,90,95,100]).tolist())

def metrics(eval_pred):
    logits,y=eval_pred; p=np.argmax(logits,axis=-1)
    return {'accuracy':accuracy_score(y,p),'macro_f1':f1_score(y,p,average='macro',zero_division=0),
            'weighted_f1':f1_score(y,p,average='weighted',zero_division=0),
            'macro_precision':precision_score(y,p,average='macro',zero_division=0),
            'macro_recall':recall_score(y,p,average='macro',zero_division=0)}
checkpoint_dir=ROOT/'models/checkpoints'
best_dir=ROOT/'models/best_model'
steps=max(1,math.ceil(len(ds['train'])/(CFG['train_batch_size']*CFG['gradient_accumulation_steps'])))
interval=min(CFG['save_steps'],steps)
args=TrainingArguments(output_dir=str(checkpoint_dir),num_train_epochs=CFG['epochs'],
    per_device_train_batch_size=CFG['train_batch_size'],per_device_eval_batch_size=CFG['eval_batch_size'],
    gradient_accumulation_steps=CFG['gradient_accumulation_steps'],learning_rate=CFG['learning_rate'],
    weight_decay=CFG['weight_decay'],warmup_ratio=CFG['warmup_ratio'],label_smoothing_factor=CFG['label_smoothing_factor'],gradient_checkpointing=CFG['gradient_checkpointing'],gradient_checkpointing_kwargs={'use_reentrant':False},fp16=CFG['fp16'],bf16=False,tf32=False,
    optim='adamw_torch',lr_scheduler_type='linear',max_grad_norm=1.0,
    eval_strategy='steps',save_strategy='steps',eval_steps=interval,save_steps=interval,save_total_limit=2,
    load_best_model_at_end=True,metric_for_best_model='macro_f1',greater_is_better=True,
    logging_steps=50,logging_first_step=True,group_by_length=True,dataloader_num_workers=2,dataloader_pin_memory=True,eval_accumulation_steps=32,restore_callback_states_from_checkpoint=True,report_to='none',seed=CFG['seed'],data_seed=CFG['seed'],save_safetensors=True)
completed=(ROOT/'COMPLETE.json').exists() and (best_dir/'model.safetensors').exists()
if completed:
    model=AutoModelForSequenceClassification.from_pretrained(best_dir)
trainer=Trainer(model=model,args=args,train_dataset=ds['train'],eval_dataset=ds['validation'],processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer,pad_to_multiple_of=8),compute_metrics=metrics,callbacks=[EarlyStoppingCallback(early_stopping_patience=CFG['early_stopping_patience'],early_stopping_threshold=0.001)])
# Skip incomplete checkpoints (e.g. disconnected during save).
valid=[]
for p in checkpoint_dir.glob('checkpoint-*'):
    if p.name.split('-')[-1].isdigit() and all((p/n).is_file() and (p/n).stat().st_size>0 for n in ['model.safetensors','trainer_state.json','optimizer.pt','scheduler.pt','rng_state.pth']):
        try:
            state=json.loads((p/'trainer_state.json').read_text())
            best=state.get('best_model_checkpoint')
            if not best or (Path(best)/'model.safetensors').is_file(): valid.append(p)
        except (ValueError,OSError): pass
last=str(max(valid,key=lambda p:int(p.name.split('-')[-1]))) if valid else None
if not completed and list(checkpoint_dir.glob('checkpoint-*')) and last is None:
    raise RuntimeError('No complete resumable checkpoint; inspect Drive before starting a new run.')
if completed:
    print('Completed run: loaded saved best model.')
else:
    print('Resume:',last or 'new training run')
    trainer.train(resume_from_checkpoint=last)
    trainer.save_model(str(best_dir)); tokenizer.save_pretrained(best_dir)
    save_json(ROOT/'reports/training_history.json',trainer.state.log_history)
validation_metrics=trainer.evaluate()
save_json(ROOT/'reports/validation_metrics.json',validation_metrics)
display(pd.DataFrame([validation_metrics]))

pred=trainer.predict(ds['test']); y=pred.label_ids; p=pred.predictions.argmax(axis=-1)
names=[id2label[i] for i in range(len(labels))]
per_class=classification_report(y,p,labels=list(range(len(labels))),target_names=names,output_dict=True,zero_division=0)
report={'evaluation_target':'held-out inherited pseudo-labels, NOT independent human ground truth','model':CFG['model_name'],'model_dir':str(best_dir),'test_metrics':pred.metrics,'per_class':per_class,'best_checkpoint':trainer.state.best_model_checkpoint or (json.loads((ROOT/'reports/classification_report.json').read_text()).get('best_checkpoint') if (ROOT/'reports/classification_report.json').exists() else None),'run_id':run_id}
save_json(ROOT/'reports/classification_report.json',report)
frame=frames['test'][['article_id','label','label_id']].copy(); frame['predicted_label']=[id2label[int(i)] for i in p]; frame['correct']=y==p
frame.to_csv(ROOT/'reports/test_predictions.csv',index=False)
display(pd.DataFrame([pred.metrics]))
display(pd.DataFrame(per_class).T.round(4))
fig,ax=plt.subplots(figsize=(12,10)); ConfusionMatrixDisplay.from_predictions(y,p,labels=list(range(len(labels))),display_labels=names,xticks_rotation=75,ax=ax,cmap='Blues',colorbar=False); ax.set_title('Held-out pseudo-label evaluation'); fig.tight_layout(); fig.savefig(ROOT/'reports/confusion_matrix.png',dpi=160); plt.show(); plt.close(fig)
history_path=ROOT/'reports/training_history.json'
if history_path.exists():
    history=pd.DataFrame(json.loads(history_path.read_text()))
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    for key,label in [('loss','Training'),('eval_loss','Validation')]:
        if key in history:
            z=history.dropna(subset=[key]); axes[0].plot(z.step,z[key],label=label)
    axes[0].set(title='Loss history',xlabel='Optimiser step',ylabel='Loss'); axes[0].legend()
    if 'eval_macro_f1' in history:
        z=history.dropna(subset=['eval_macro_f1']); axes[1].plot(z.step,z.eval_macro_f1,marker='o',color='#0d9488')
    axes[1].set(title='Validation macro F1',xlabel='Optimiser step',ylabel='F1'); fig.tight_layout(); fig.savefig(ROOT/'reports/training_curves.png',dpi=160); plt.show(); plt.close(fig)
save_json(BASE/'latest_run.json',{'path':str(ROOT),'model':str(best_dir)})
save_json(ROOT/'COMPLETE.json',{'test_metrics':pred.metrics,'run_id':run_id})
print('TRAINING AND TESTING COMPLETE:',ROOT)

def predict_news(title,summary):
    trained=trainer.model.eval()
    device=next(trained.parameters()).device
    inputs=tokenizer(title,summary,truncation=True,max_length=CFG['max_length'],return_tensors='pt').to(device)
    with torch.inference_mode(): scores=trained(**inputs).logits.softmax(dim=-1)[0]
    i=int(scores.argmax()); return {'label':id2label[i],'uncalibrated_softmax_score':float(scores[i])}
predict_news('Scientists discover a new planet','Researchers have discovered a planet orbiting a distant star.')
