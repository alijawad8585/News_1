# Extracted code cells from drive_DeBERTa_V3_Merged11_SoftWeighted_Training.ipynb; preserve notebook as source of execution context.

# 1. Dependencies (preserve PyTorch and CUDA)
import sys, subprocess
from importlib import metadata
pins = {'transformers':'4.55.4','tokenizers':'0.21.4','sentencepiece':'0.2.1','huggingface-hub':'0.36.2'}
def version(pkg):
    try: return metadata.version(pkg)
    except metadata.PackageNotFoundError: return None
needed = [f'{k}=={v}' for k,v in pins.items() if version(k)!=v]
for k,spec in {'accelerate':'accelerate>=1.0,<2','safetensors':'safetensors','scikit-learn':'scikit-learn','numpy':'numpy','pandas':'pandas','matplotlib':'matplotlib','tqdm':'tqdm'}.items():
    if version(k) is None: needed.append(spec)
if needed:
    subprocess.check_call([sys.executable,'-m','pip','install','--no-cache-dir',*needed])
    raise RuntimeError('Installation complete. Runtime > Restart session, then run Cell 1 again. Do not upgrade PyTorch.')
print('Dependencies verified:',{k:version(k) for k in pins})

# 2. Configuration and paths
from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
from importlib.metadata import version
import json, hashlib, gc, shutil, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import transformers
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from IPython.display import display
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report, ConfusionMatrixDisplay
from transformers import DebertaV2Tokenizer, DebertaV2ForSequenceClassification, Trainer, TrainingArguments, DataCollatorWithPadding, EarlyStoppingCallback, set_seed
assert transformers.__version__ == version('transformers') == '4.55.4', 'Run Cell 1 and restart session.'
assert torch.cuda.is_available(), 'Runtime > Change runtime type > T4 GPU'
assert tuple(map(int,torch.__version__.split('+')[0].split('.')[:2])) >= (2,6), 'PyTorch >=2.6 required for checkpoint resume'
assert torch.cuda.device_count() == 1, 'This experiment is configured for one GPU.'
DRIVE=Path('/content/drive/MyDrive')
V1=DRIVE/'News_DeBERTa_English_Training/runs/553223b1337cb959'
SOURCE={k:V1/'data/splits'/f'{k}.csv' for k in ('train','validation','test')}
V1_BEST=V1/'models/best_model'
DATA=DRIVE/'V3/Merged_11_Class_Dataset'
ALPHA=0.5 # 0 = no weighting; 0.5 = soft; 1 = full. Separate experiment directories.
assert ALPHA in (0.0,0.5,1.0)
ROOT=DRIVE/'V3'/f'DeBERTa_Merged11_alpha_{ALPHA:.1f}'
CHECKPOINTS=ROOT/'models/checkpoints'; BEST=ROOT/'models/best_model'; REPORTS=ROOT/'reports'
for d in (DATA,CHECKPOINTS,REPORTS): d.mkdir(parents=True,exist_ok=True)
CFG=dict(model_name='microsoft/deberta-v3-base',model_revision='8ccc9b6f36199bec6961081d44eb72fb3f7353f3',seed=42,max_length=256,epochs=3,train_batch_size=8,eval_batch_size=16,gradient_accumulation_steps=4,learning_rate=2e-5,weight_decay=0.01,warmup_ratio=0.06,label_smoothing=0.05,alpha=ALPHA,eval_save_steps=500,patience=3,threshold=0.001,fp16=True,gradient_checkpointing=True)
OLD_LABELS=['AI & Technology Industry','Business & Finance','Consumer Technology & Apps','Crime & Public Safety','Cybersecurity & Digital Safety','Entertainment & Culture','Health & Wellness','Pakistan Politics & Government','Science & Space','Shopping & Consumer Deals','Sports & Competitions','US Politics & Government']
MERGED='Technology, AI & Digital Innovation'
MERGE_MAP={s:(MERGED if s in (OLD_LABELS[0],OLD_LABELS[2]) else s) for s in OLD_LABELS}
LABELS=list(dict.fromkeys(MERGE_MAP.values())); K=len(LABELS)
id2label=dict(enumerate(LABELS)); label2id={v:k for k,v in id2label.items()}
OLD_TO_NEW=np.array([label2id[MERGE_MAP[s]] for s in OLD_LABELS],dtype=np.int64)
EXPECTED={'train':'22d2660908519f053c287bab42f1ff620910ac96e0f1e95ab6de3abfb0e61de3','validation':'0a8a6f43e2381801f821a781db0d552dd40cf646d5e8399c148d81e2bbc59926','test':'9839cc1bdb1c845bea8352e4885d929f54648f18345d90b705abbde69250aad2'}
ROWS={'train':43891,'validation':5469,'test':5475}
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def save_json(p,obj):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8'); tmp.replace(p)
def save_csv(df,p,index=False):
    p=Path(p); tmp=p.with_name(p.name+'.tmp'); df.to_csv(tmp,index=index); tmp.replace(p)
set_seed(CFG['seed'])
print('GPU:',torch.cuda.get_device_name(0),'| Output:',ROOT)
print('Original input:',SOURCE['train']); display(pd.DataFrame(CFG.items(),columns=['Parameter','Value']))

# 3. Verify original data and generate new 11-class copies (no article deletion)
frames={}
for split,path in SOURCE.items():
    assert path.is_file() and sha(path)==EXPECTED[split],f'V1 integrity mismatch: {path}'
    d=pd.read_csv(path,dtype={'article_id':str,'group_id':str},keep_default_na=False,low_memory=False)
    assert {'article_id','group_id','title','summary','label','label_id','cluster_id'}.issubset(d.columns)
    assert len(d)==ROWS[split] and d.article_id.is_unique and d.article_id.ne('').all() and d.group_id.ne('').all()
    ids=pd.to_numeric(d.label_id,errors='raise'); assert ids.notna().all() and (ids%1==0).all()
    ids=ids.astype(int); assert set(ids)==set(range(12)) and ids.map(dict(enumerate(OLD_LABELS))).eq(d.label).all()
    d['original_label']=d.label; d['original_label_id']=ids
    d['label']=d.original_label.map(MERGE_MAP); d['label_id']=d.label.map(label2id).astype(int)
    assert set(d.label_id)==set(range(K)) and K==11
    assert np.array_equal(d.label_id.to_numpy(),OLD_TO_NEW[ids.to_numpy()])
    frames[split]=d
for a,b in [('train','validation'),('train','test'),('validation','test')]:
    for col in ('article_id','group_id'):
        assert not(set(frames[a][col]) & set(frames[b][col])),f'Leakage: {col} {a}/{b}'
PATHS={k:DATA/f'{k}.csv' for k in frames}
# Existing copies are verified before reuse; no silent replacement of different datasets.
for k,d in frames.items():
    p=PATHS[k]
    if p.exists():
        existing=pd.read_csv(p,dtype={'article_id':str,'group_id':str},keep_default_na=False,low_memory=False)
        pd.testing.assert_frame_equal(existing,d,check_dtype=False)
    else: save_csv(d,p)
counts=pd.DataFrame({k:d.label.value_counts().reindex(LABELS) for k,d in frames.items()})
assert counts.loc[MERGED,'train']==7411 and counts.train.sum()==43891
assert counts.loc[MERGED,'validation']==934 and counts.loc[MERGED,'test']==928
assert counts.sum().to_dict()==ROWS
train_counts=counts.train.to_numpy(dtype=np.float64)
# Normalise to mean weight 1 over the TRAINING samples only.
w=(len(frames['train'])/(K*train_counts))**ALPHA
w=w/np.average(w,weights=train_counts)
WEIGHTS=torch.tensor(w,dtype=torch.float32)
counts['class_weight']=w
save_csv(counts,REPORTS/'class_distribution_and_weights.csv',index=True)
save_json(DATA/'label_mapping.json',{'labels':LABELS,'label_to_id':label2id,'old_to_new':MERGE_MAP,'original_cluster_ids_preserved':True})
split_hash={k:sha(p) for k,p in PATHS.items()}
identity={'experiment':'merged11-soft-weight-v1','config':CFG,'original_hashes':EXPECTED,'new_hashes':split_hash,'labels':LABELS,'weights':w.tolist(),'loss':'target-weighted per-example smoothed cross entropy, sample mean'}
identity_file=ROOT/'experiment_identity.json'
if identity_file.exists(): assert json.loads(identity_file.read_text())==identity,'Experiment configuration changed; use a new ROOT.'
else:
    assert not BEST.exists() and not list(CHECKPOINTS.glob('checkpoint-*')),'Existing model without identity; inspect first.'
    save_json(identity_file,identity)
assert all(sha(SOURCE[k])==EXPECTED[k] for k in SOURCE)
save_json(REPORTS/'dataset_summary.json',{'rows':ROWS,'total':sum(ROWS.values()),'classes':K,'removed':0,'group_overlap':False,'new_hashes':split_hash,'new_paths':{k:str(p) for k,p in PATHS.items()}})
save_json(REPORTS/'environment.json',{k:version(k) for k in ['torch','transformers','accelerate','sentencepiece','tokenizers','huggingface-hub','numpy','pandas','scikit-learn']})
display(counts.round(4)); print('New CSVs:',DATA)
fig,ax=plt.subplots(figsize=(10,7)); counts.train.plot.barh(ax=ax); ax.set_title('Merged 11-class training distribution'); ax.set_xlabel('Articles'); fig.tight_layout(); fig.savefig(REPORTS/'class_distribution.png',dpi=180); plt.show(); plt.close(fig)
fig,ax=plt.subplots(figsize=(10,7)); counts.class_weight.plot.barh(ax=ax); ax.axvline(1,ls='--'); ax.set_title(f'Normalised training class weights (alpha={ALPHA})'); fig.tight_layout(); fig.savefig(REPORTS/'class_weights.png',dpi=180); plt.show(); plt.close(fig)
print('DATASET VERIFIED | 11 classes | 0 rows removed | no ID/group overlap')

# 4. Initialise fresh pretrained model, or resume a complete V3 checkpoint
TRAIN_DONE=ROOT/'TRAINING_COMPLETE.json'
completed=TRAIN_DONE.is_file()
if completed:
    assert sha(BEST/'model.safetensors')==json.loads(TRAIN_DONE.read_text())['best_model_sha256']
def checkpoint_candidates():
    valid=[]
    for p in CHECKPOINTS.glob('checkpoint-*'):
        if not p.name.rsplit('-',1)[-1].isdigit(): continue
        needed=['model.safetensors','config.json','spm.model','trainer_state.json','optimizer.pt','scheduler.pt','rng_state.pth']
        if not all((p/x).is_file() and (p/x).stat().st_size>0 for x in needed): continue
        try:
            s=json.loads((p/'trainer_state.json').read_text()); best=s.get('best_model_checkpoint')
            if s['global_step']!=int(p.name.rsplit('-',1)[-1]): continue
            if best and not (Path(best)/'model.safetensors').is_file(): continue
            valid.append(p)
        except (OSError,ValueError,KeyError): continue
    return sorted(valid,key=lambda p:int(p.name.rsplit('-',1)[-1]))
valid=checkpoint_candidates(); resume=str(valid[-1]) if valid and not completed else None
if not completed and list(CHECKPOINTS.glob('checkpoint-*')) and resume is None:
    raise RuntimeError('No complete resumable checkpoint. Inspect existing files; do not silently restart.')
for name in ('trainer','model','eval_model','baseline_model'):
    if name in globals(): del globals()[name]
gc.collect(); torch.cuda.empty_cache(); set_seed(CFG['seed'])
if completed or resume:
    path=str(BEST) if completed else resume
    tokenizer=DebertaV2Tokenizer.from_pretrained(path,local_files_only=True)
    model=DebertaV2ForSequenceClassification.from_pretrained(path,local_files_only=True)
    print('Completed model reused' if completed else f'Resuming {resume}')
else:
    tokenizer=DebertaV2Tokenizer.from_pretrained(CFG['model_name'],revision=CFG['model_revision'])
    model=DebertaV2ForSequenceClassification.from_pretrained(CFG['model_name'],revision=CFG['model_revision'],num_labels=K,id2label=id2label,label2id=label2id)
    print('Fresh pretrained DeBERTa; new 11-class head (not V1 fine-tuned weights).')
assert model.config.num_labels==K and {int(k):v for k,v in model.config.id2label.items()}==id2label
print('Trainable parameters:',sum(p.numel() for p in model.parameters() if p.requires_grad))

# 5. Tokenisation, weighted loss and Trainer
class NewsDataset(torch.utils.data.Dataset):
    def __init__(self,frame,tokenizer):
        self.enc=tokenizer(frame.title.astype(str).tolist(),frame.summary.astype(str).tolist(),truncation=True,max_length=CFG['max_length'],padding=False)
        self.labels=frame.label_id.astype(int).tolist()
    def __len__(self): return len(self.labels)
    def __getitem__(self,i): return {**{k:v[i] for k,v in self.enc.items()},'labels':self.labels[i]}
# Do not use test for training or selection.
ds={k:NewsDataset(frames[k],tokenizer) for k in ('train','validation')}
# Each article's smoothed CE is weighted by its target-class weight.
# Unlike torch cross_entropy(weight=...,label_smoothing=...), this weights the whole example.
# Divide by accumulated sample count, not sum of weights or micro-batch count.
def weighted_loss(outputs,labels,num_items_in_batch=None):
    logits=outputs.logits.float(); labels=labels.reshape(-1).long()
    per=F.cross_entropy(logits,labels,reduction='none',label_smoothing=CFG['label_smoothing'])
    weighted=per*WEIGHTS.to(logits.device)[labels]
    denom=labels.numel() if num_items_in_batch is None else num_items_in_batch
    denom=torch.as_tensor(denom,device=logits.device,dtype=torch.float32).clamp_min(1)
    return weighted.sum()/denom
# Quick loss and gradient sanity test before expensive training.
from types import SimpleNamespace
z=torch.randn(8,K,requires_grad=True); yy=torch.arange(8)%K
loss=weighted_loss(SimpleNamespace(logits=z),yy,8); loss.backward()
assert torch.isfinite(loss) and torch.isfinite(z.grad).all()
print('Weighted loss smoke test:',float(loss.detach()))
def metrics(eval_pred):
    logits,y=eval_pred
    if isinstance(logits,tuple): logits=logits[0]
    y=np.asarray(y).reshape(-1); p=np.asarray(logits).argmax(axis=-1).reshape(-1)
    assert len(y)==len(p)
    return {'accuracy':accuracy_score(y,p),'macro_f1':f1_score(y,p,labels=list(range(K)),average='macro',zero_division=0),'weighted_f1':f1_score(y,p,labels=list(range(K)),average='weighted',zero_division=0),'macro_precision':precision_score(y,p,labels=list(range(K)),average='macro',zero_division=0),'macro_recall':recall_score(y,p,labels=list(range(K)),average='macro',zero_division=0)}
args=TrainingArguments(output_dir=str(CHECKPOINTS),num_train_epochs=CFG['epochs'],per_device_train_batch_size=CFG['train_batch_size'],per_device_eval_batch_size=CFG['eval_batch_size'],gradient_accumulation_steps=CFG['gradient_accumulation_steps'],learning_rate=CFG['learning_rate'],weight_decay=CFG['weight_decay'],warmup_ratio=CFG['warmup_ratio'],label_smoothing_factor=0.0, # smoothing is applied once in custom loss
    gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},fp16=True,bf16=False,tf32=False,optim='adamw_torch',lr_scheduler_type='linear',max_grad_norm=1.0,eval_strategy='steps',save_strategy='steps',eval_steps=CFG['eval_save_steps'],save_steps=CFG['eval_save_steps'],save_total_limit=3,load_best_model_at_end=True,metric_for_best_model='macro_f1',greater_is_better=True,logging_steps=50,logging_first_step=True,group_by_length=True,dataloader_num_workers=2,dataloader_pin_memory=True,eval_accumulation_steps=32,restore_callback_states_from_checkpoint=True,report_to='none',seed=42,data_seed=42,save_safetensors=True)
trainer=Trainer(model=model,args=args,train_dataset=ds['train'],eval_dataset=ds['validation'],processing_class=tokenizer,data_collator=DataCollatorWithPadding(tokenizer,pad_to_multiple_of=8),compute_metrics=metrics, compute_loss_func=weighted_loss,callbacks=[EarlyStoppingCallback(early_stopping_patience=CFG['patience'],early_stopping_threshold=CFG['threshold'])])
print('Trainer ready | alpha:',ALPHA,'| maximum epochs:',CFG['epochs'],'| effective batch:',CFG['train_batch_size']*CFG['gradient_accumulation_steps'])

# 6. Train, resume if needed, save best checkpoint and training history
if not completed:
    result=trainer.train(resume_from_checkpoint=resume)
    save_json(REPORTS/'training_metrics.json',result.metrics)
    save_json(REPORTS/'training_history.json',trainer.state.log_history)
    staging=BEST.with_name('best_model_staging_'+str(time.time_ns())); staging.mkdir(parents=True)
    trainer.save_model(str(staging)); tokenizer.save_pretrained(str(staging))
    assert (staging/'model.safetensors').is_file() and (staging/'spm.model').is_file()
    if BEST.exists(): BEST.rename(BEST.with_name('best_model_interrupted_'+str(time.time_ns())))
    staging.rename(BEST)
    save_json(TRAIN_DONE,{'best_checkpoint':trainer.state.best_model_checkpoint,'best_validation_macro_f1':trainer.state.best_metric,'global_step':trainer.state.global_step,'best_model_sha256':sha(BEST/'model.safetensors'),'epochs_completed':float(trainer.state.epoch),'max_epochs':CFG['epochs'],'planned_max_steps':trainer.state.max_steps,'early_stopping_patience':CFG['patience'],'early_stopping_threshold':CFG['threshold'],'stopped_before_step_budget':trainer.state.global_step<trainer.state.max_steps})
    completed=True
else: print('Already complete; no retraining.')
assert TRAIN_DONE.is_file()
print('TRAINING COMPLETE:',BEST); display(pd.DataFrame([json.loads(TRAIN_DONE.read_text())]))
hist=pd.DataFrame(json.loads((REPORTS/'training_history.json').read_text())); save_csv(hist,REPORTS/'training_history.csv')
for cols,name,ylabel in [(['loss','eval_loss'],'training_loss','Weighted training/evaluation loss'),(['eval_accuracy','eval_macro_f1'],'validation_scores','Score')]:
    fig,ax=plt.subplots(figsize=(10,5))
    for col in cols:
        if col in hist:
            d=hist.dropna(subset=[col]); ax.plot(d.step,d[col],label=col)
    ax.set_xlabel('Optimisation step'); ax.set_ylabel(ylabel); ax.legend(); fig.tight_layout(); fig.savefig(REPORTS/f'{name}.png',dpi=180); plt.show(); plt.close(fig)

# 7. Sequential evaluation functions: same row order and no Trainer alignment issue
assert sha(BEST/'model.safetensors')==json.loads(TRAIN_DONE.read_text())['best_model_sha256']
# Free Trainer/model GPU memory. Saved weights stay on Drive.
for name in ('trainer','model','eval_model','baseline_model'):
    if name in globals(): del globals()[name]
gc.collect(); torch.cuda.empty_cache()
def evaluate(split,baseline=False):
    assert sha(PATHS[split])==split_hash[split] and sha(SOURCE[split])==EXPECTED[split]
    d=frames[split]; y=d.label_id.to_numpy(dtype=np.int64)
    path=V1_BEST if baseline else BEST
    tok=DebertaV2Tokenizer.from_pretrained(str(path),local_files_only=True)
    net=DebertaV2ForSequenceClassification.from_pretrained(str(path),local_files_only=True).to('cuda').eval()
    expected_map=dict(enumerate(OLD_LABELS)) if baseline else id2label
    assert {int(k):v for k,v in net.config.id2label.items()}==expected_map
    pred=[]; article_ids=[]; probabilities=[]; old_preds=[]; raw_losses=[]; merged_nll=[]; started=time.perf_counter()
    with torch.inference_mode():
        for start in tqdm(range(0,len(d),CFG['eval_batch_size']),desc=f'{"V1 mapped" if baseline else "V3"} {split}'):
            b=d.iloc[start:start+CFG['eval_batch_size']]
            inputs=tok(b.title.astype(str).tolist(),b.summary.astype(str).tolist(),padding=True,truncation=True,max_length=CFG['max_length'],pad_to_multiple_of=8,return_tensors='pt').to('cuda')
            with torch.autocast(device_type='cuda',dtype=torch.float16): logits=net(**inputs).logits
            probs=logits.float().softmax(-1).cpu().numpy(); assert np.isfinite(probs).all()
            assert probs.shape==(len(b),12 if baseline else K)
            if baseline:
                old=probs.argmax(-1); old_preds.extend(old.tolist()); p=OLD_TO_NEW[old]
                newp=np.zeros((len(b),K),dtype=np.float32)
                for i,j in enumerate(OLD_TO_NEW): newp[:,j]+=probs[:,i]
            else:
                newp=probs; p=newp.argmax(-1)
                raw_losses.extend(F.cross_entropy(logits.float(),torch.tensor(b.label_id.tolist(),device='cuda'),reduction='none',label_smoothing=CFG['label_smoothing']).cpu().tolist())
            pred.extend(p.tolist()); probabilities.extend(newp.tolist()); article_ids.extend(b.article_id.tolist())
            merged_nll.extend((-np.log(np.clip(newp[np.arange(len(b)),b.label_id.to_numpy()],1e-30,1))).tolist())
    del net,tok; gc.collect(); torch.cuda.empty_cache()
    p=np.asarray(pred,dtype=np.int64); prob=np.asarray(probabilities,dtype=np.float32)
    assert article_ids==d.article_id.tolist() and len(p)==len(y) and prob.shape==(len(y),K)
    name=('V1_mapped' if baseline else 'V3')+'_'+split
    m={'accuracy':float(accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,labels=list(range(K)),average='macro',zero_division=0)),'weighted_f1':float(f1_score(y,p,labels=list(range(K)),average='weighted',zero_division=0)),'macro_precision':float(precision_score(y,p,labels=list(range(K)),average='macro',zero_division=0)),'macro_recall':float(recall_score(y,p,labels=list(range(K)),average='macro',zero_division=0)),'correct':int((y==p).sum()),'incorrect':int((y!=p).sum()),'rows':len(y),'merged_probability_nll':float(np.mean(merged_nll)),'seconds':time.perf_counter()-started}
    if not baseline:
        m['unweighted_smoothed_loss']=float(np.mean(raw_losses)); m['weighted_smoothed_loss']=float(np.mean(np.array(raw_losses)*w[y]))
    else:
        m['original_12_class_accuracy']=float(accuracy_score(d.original_label_id,np.array(old_preds)))
        m['prediction_rule']='map V1 hard argmax predictions, not argmax of summed probabilities'
    result=d[['article_id','group_id','title','summary','cluster_id','original_label','original_label_id','label','label_id']].copy()
    result['predicted_label_id']=p; result['predicted_label']=[id2label[i] for i in p]; result['correct']=p==y
    result['assigned_class_probability']=prob[np.arange(len(p)),p]
    result['actual_label_probability']=prob[np.arange(len(y)),y]
    if baseline: result['original_predicted_label']=[OLD_LABELS[i] for i in old_preds]
    save_csv(result,REPORTS/f'{name}_predictions.csv'); save_csv(result.loc[~result.correct],REPORTS/f'{name}_misclassified.csv')
    table=pd.DataFrame(classification_report(y,p,labels=list(range(K)),target_names=LABELS,output_dict=True,zero_division=0)).T
    save_csv(table,REPORTS/f'{name}_class_metrics.csv',index=True); save_json(REPORTS/f'{name}_metrics.json',m)
    fig,ax=plt.subplots(figsize=(12,10)); ConfusionMatrixDisplay.from_predictions(y,p,labels=list(range(K)),display_labels=LABELS,xticks_rotation=75,cmap='Blues',colorbar=False,ax=ax); ax.set_title(name+' confusion matrix'); fig.tight_layout(); fig.savefig(REPORTS/f'{name}_confusion_matrix.png',dpi=180); plt.show(); plt.close(fig)
    print(name,'| correct:',m['correct'],'| accuracy:',round(m['accuracy']*100,4),'| Macro F1:',round(m['macro_f1']*100,4)); display(table.round(4))
    return m,table

def compare(split,old,new,old_table,new_table):
    keys=['accuracy','macro_f1','weighted_f1','macro_precision','macro_recall']; t=pd.DataFrame({'V1_mapped':[old[k] for k in keys],'V3':[new[k] for k in keys]},index=keys); t['Delta_pp']=100*(t.V3-t.V1_mapped); save_csv(t,REPORTS/f'{split}_same_taxonomy_comparison.csv',index=True); display(t.round(6))
    c=pd.DataFrame({'V1_mapped_F1':old_table.loc[LABELS,'f1-score'],'V3_F1':new_table.loc[LABELS,'f1-score'],'V1_mapped_recall':old_table.loc[LABELS,'recall'],'V3_recall':new_table.loc[LABELS,'recall']}); c['F1_delta_pp']=100*(c.V3_F1-c.V1_mapped_F1); c['Recall_delta_pp']=100*(c.V3_recall-c.V1_mapped_recall); save_csv(c,REPORTS/f'{split}_class_comparison.csv',index=True); display(c.round(4))
    fig,ax=plt.subplots(figsize=(10,7)); c[['V1_mapped_F1','V3_F1']].plot.barh(ax=ax); ax.set_xlim(0,1); ax.set_title(split.title()+' F1: same 11-class taxonomy'); fig.tight_layout(); fig.savefig(REPORTS/f'{split}_class_comparison.png',dpi=180); plt.show(); plt.close(fig)
    return t

# 8. Validation: compare V3 and original V1 mapped to the same 11 classes
v3_val,v3_val_classes=evaluate('validation')
v1_val,v1_val_classes=evaluate('validation',baseline=True)
val_comparison=compare('validation',v1_val,v3_val,v1_val_classes,v3_val_classes)
print('VALIDATION COMPLETE. Select configurations using validation only.')
print('Original V1 12-class accuracy (reference):',v1_val['original_12_class_accuracy'])
print('V1 mapped baseline accuracy:',v1_val['accuracy'])
print('V3 validation accuracy:',v3_val['accuracy'])
print('V3 validation macro F1:',v3_val['macro_f1'])

# 9. Final testing (explicit opt-in after validation selection)
RUN_FINAL_TEST=False # Set True after selecting the final configuration using validation.
if RUN_FINAL_TEST:
    assert (REPORTS/'validation_same_taxonomy_comparison.csv').is_file()
    v3_test,v3_test_classes=evaluate('test')
    v1_test,v1_test_classes=evaluate('test',baseline=True)
    compare('test',v1_test,v3_test,v1_test_classes,v3_test_classes)
    summary={'experiment':ROOT.name,'config':CFG,'train_rows':ROWS['train'],'validation_rows':ROWS['validation'],'test_rows':ROWS['test'],'classes':K,'class_weights':dict(zip(LABELS,w.tolist())),'dataset_paths':{k:str(v) for k,v in PATHS.items()},'best_model':str(BEST),'training_completion':json.loads(TRAIN_DONE.read_text()),'validation':{'V1_mapped':json.loads((REPORTS/'V1_mapped_validation_metrics.json').read_text()),'V3':json.loads((REPORTS/'V3_validation_metrics.json').read_text())},'test':{'V1_mapped':v1_test,'V3':v3_test},'limitations':['Pseudo-label agreement, not human ground truth','Previously exposed test set','Merged taxonomy differs from original 12 classes','Hard prediction mapping baseline; compare alpha=0 for weighting effect','Single seed; near-duplicate events not independently audited']}
    assert all(sha(SOURCE[k])==EXPECTED[k] and sha(PATHS[k])==split_hash[k] for k in SOURCE)
    save_json(ROOT/'COMPLETE.json',summary); print('FINAL TEST COMPLETE:',ROOT)
else: print('Test skipped. Set RUN_FINAL_TEST=True only after validation-based selection.')

# 10. Optional training accuracy and generalisation gap (no weight updates)
RUN_TRAIN_EVAL=True
if RUN_TRAIN_EVAL:
    v3_train,v3_train_classes=evaluate('train')
    v=json.loads((REPORTS/'V3_validation_metrics.json').read_text())
    report={'train':v3_train,'validation':v,'train_validation_gap_pp':100*(v3_train['accuracy']-v['accuracy'])}
    test_path=REPORTS/'V3_test_metrics.json'
    if test_path.is_file():
        t=json.loads(test_path.read_text()); report['test']=t; report['train_test_gap_pp']=100*(v3_train['accuracy']-t['accuracy'])
    save_json(REPORTS/'generalisation_gap.json',report)
    display(pd.DataFrame({k:{'Accuracy (%)':100*v['accuracy'],'Macro F1 (%)':100*v['macro_f1'],'Loss (unweighted smoothed)':v['unweighted_smoothed_loss']} for k,v in report.items() if k in ('train','validation','test')}).T)
    print('Training evaluation saved:',REPORTS)
