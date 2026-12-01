#!/usr/bin/env python3
"""CSCWD held-out evaluation. Test outcomes are loaded only by evaluate after lock."""
import argparse, csv, hashlib, json, random, sys, importlib.metadata as md
from pathlib import Path
import cscwd_control_v1 as c
import cscwd_binary_v1 as b

ROOT=c.ROOT
TEST=ROOT/'DAIC-WOZ'
MODES=c.MODES
LR_NAMES=('M1_original_full','M2_matched','M2_matched_marked','length_only_full','clinical_ablation_full')
Q_NAMES=('M3_original','M4_matched_neutral','M5_full_neutral','B4_matched_binary','B5_full_binary')
NAMES=LR_NAMES+Q_NAMES
LIMIT=32768
GEN=96
SEED=20261126
BOOT=2000

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text())
def write(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp'); c.write(tmp,obj); tmp.replace(p)
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def ids_of(rows): return {s['id'] for s in rows}
def subject(path,pid,m):
    p=path/f'{pid}_P/{pid}_TRANSCRIPT.csv'
    turns=[(r['speaker'].strip().lower(),r['value'].strip()) for r in m.read_table(p) if r['speaker'].strip().lower() in MODES[:2] and r['value'].strip()]
    return dict(id=pid,turns=turns,file_hash=sha(p))
def directory_ids():
    ids=sorted(int(p.name[:-2]) for p in TEST.glob('*_P') if p.is_dir() and p.name[:-2].isdigit())
    require(len(ids)==47 and len(set(ids))==47,'Expected 47 Test participant directories')
    return ids

def setup():
    m=c.load_original(); train=c.load_train(m)
    prior=ROOT/'daic_cscwd_2027/dev_control_v1'
    binary=ROOT/'daic_cscwd_2027/dev_binary_v1'
    d=read(prior/'config.json'); bc=read(binary/'config.json'); seg=read(prior/'segments.json')
    require(d['source_sha256']==sha(c.SOURCE) and d['script_sha256']==sha(Path(c.__file__)) and d['neutral_prompt']==c.NEUTRAL and d['original_prompt']==m.PROMPT and d['clinical_regex']==c.CLINICAL.pattern and d['model']==str(m.MODEL) and d['full_limit']==LIMIT,'Dev control configuration mismatch')
    require(bc['script']==sha(Path(b.__file__)) and bc['prior_config']==sha(prior/'config.json') and bc['segments']==sha(prior/'segments.json') and bc['prompt']==b.PROMPT and bc['source']==sha(c.SOURCE) and bc['model']==str(m.MODEL) and bc['full_limit']==LIMIT and bc['max_new_tokens']==GEN and bc['thinking'] is False and bc['do_sample'] is False and bc['num_beams']==1,'Dev binary configuration mismatch')
    for s in train:
        k=str(s['id']); require(d['data_hashes'][k]==s['file_hash'] and d['train_labels'][k]==s['label'],f'Train input changed: {k}')
        ix=seg[k]; require(ix==sorted(set(ix)) and all(0<=i<len(s['turns']) for i in ix),f'Bad Train indices: {k}')
    dev_ids={int(r['Participant_ID']) for r in m.read_table(TEST/'dev_split_Depression_AVEC2017.csv')}
    ti=directory_ids(); require(len(dev_ids)==35 and not (set(ti)&(ids_of(train)|dev_ids)) and not (ids_of(train)&dev_ids),'Split overlap')
    test=[subject(TEST,i,m) for i in ti]
    common=[s for s in test if all(any(w==mode for w,t in s['turns']) for mode in MODES[:2])]
    excluded=sorted(set(ti)-ids_of(common)); require(common,'No common Test cohort')
    config=dict(protocol='CSCWD held-out v1',test_ids=ti,common_ids=[s['id'] for s in common],excluded_missing_speaker=excluded,train_ids=[s['id'] for s in train],train_label_file_sha256=sha(TEST/'train_split_Depression_AVEC2017.csv'),train_segments_sha256=sha(prior/'segments.json'),dev_config_sha256=sha(prior/'config.json'),dev_binary_config_sha256=sha(binary/'config.json'),source_sha256=sha(c.SOURCE),control_sha256=sha(Path(c.__file__)),binary_sha256=sha(Path(b.__file__)),test_script_sha256=sha(Path(__file__)),test_transcript_sha256={str(s['id']):s['file_hash'] for s in test},model=str(m.MODEL),model_config_sha256=sha(m.MODEL/'config.json'),prompts={'original':m.PROMPT,'neutral':c.NEUTRAL,'binary':b.PROMPT},clinical_regex=c.CLINICAL.pattern,conditions=list(NAMES),modes=list(MODES),matched_budget=1536,full_limit=LIMIT,max_new_tokens=GEN,thinking=False,do_sample=False,num_beams=1,dtype='bfloat16',threshold=10,bootstrap_replicates=BOOT,bootstrap_seed=SEED,versions={k:md.version(k) for k in ('scikit-learn','transformers','torch')},cohort_rule='all Test directories with both speakers; all conditions use same cohort; abort if matched input empty or full input exceeds budget; no truncation',primary_contrasts=['M1 vs M5 speaker interaction','M1 vs B5 speaker interaction','Full vs Participant within M1/M5/B5'],metrics=['macro_f1','positive_f1','accuracy','confusion_matrix','auroc where continuous score available','mae where PHQ8 score available'])
    return m,train,common,seg,config

def doc(m,s,ids,name,mode):
    if name in ('M3_original','M4_matched_neutral','B4_matched_binary'): return m.render(s['turns'],ids,mode)
    return 'Chronologically ordered interview turns follow.\n'+'\n'.join(f'{w.title()}: {t}' for w,t in c.subset(s,mode,range(len(s['turns']))))
def prompt(m,name): return m.PROMPT if name=='M3_original' else b.PROMPT if name.startswith('B') else c.NEUTRAL

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--stage',required=True,choices=['prepare','lr','qwen','lock','evaluate']); ap.add_argument('--out',type=Path,default=Path('test_frozen_v1')); ap.add_argument('--labels',type=Path); a=ap.parse_args()
    require((a.stage=='evaluate')==(a.labels is not None),'--labels is required only for evaluate')
    m,train,test,trseg,cfg=setup(); out=a.out; cp=out/'config.json'; sp=out/'segments.json'; lp=out/'input_lengths.json'; lock=out/'prediction_lock.json'; lrpath=out/'lr_predictions.json'; qp=out/'qwen_predictions.jsonl'
    out.mkdir(parents=True,exist_ok=True)
    if a.stage=='prepare':
        require(not lock.exists(),'Predictions already locked')
        if cp.exists(): require(read(cp)==cfg,'Config changed')
        else: write(cp,cfg)
        from transformers import AutoProcessor
        proc=AutoProcessor.from_pretrained(m.MODEL,local_files_only=True)
        seg={}; lengths={}
        for s in test:
            ix,_=m.prepare_inputs(proc,s['turns']); seg[str(s['id'])]=ix
            for mode in MODES:
                require(bool(c.subset(s,mode,ix)),f'Empty matched view {s["id"]} {mode}; stop before labels')
                for name in Q_NAMES:
                    n=int(c.encode(proc,prompt(m,name),doc(m,s,ix,name,mode))['input_ids'].shape[-1]); lengths[f'{name}/{mode}/{s["id"]}']=n
                    lim=1536 if name in ('M3_original','M4_matched_neutral') else LIMIT
                    require(n<=lim,f'Input exceeds limit {name} {mode} {s["id"]} {n}; stop before labels')
        for p,obj in [(sp,seg),(lp,lengths)]:
            if p.exists(): require(read(p)==obj,f'Prepared input changed: {p}')
            else: write(p,obj)
        print('Test dirs:',len(cfg['test_ids']),'common:',len(test),'excluded:',cfg['excluded_missing_speaker'],'max input:',max(lengths.values()),flush=True); return
    require(cp.exists() and read(cp)==cfg and sp.exists() and lp.exists(),'Prepare first or config changed')
    seg=read(sp); lengths=read(lp); require(set(seg)=={str(s['id']) for s in test},'Segment cohort mismatch')
    expected=lambda names:{(n,mode,s['id']) for n in names for mode in MODES for s in test}
    def key(r): return (r['condition'],r['mode'],r['id'])
    def load_q():
        rows=[json.loads(l) for l in qp.read_text().splitlines() if l.strip()] if qp.exists() else []
        by={key(r):r for r in rows}; require(len(by)==len(rows) and set(by)<=expected(Q_NAMES),'Invalid Qwen cache')
        for k,r in by.items():
            require(r['input_tokens']==lengths[f'{k[0]}/{k[1]}/{k[2]}'],'Cached length changed')
            if k[0].startswith('B'): require(b.parse(r['raw'])==r['prediction'] and r['score'] is None,'Invalid cached binary')
            else: require(m.extract_score(r['raw'])==r['score'] and r['prediction']==int(r['score']>=10),'Invalid cached score')
        return by
    if a.stage in ('lr','qwen'):
        require(not lock.exists(),'Locked: no further predictions allowed')
    if a.stage=='lr':
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        rows=[]
        for name in LR_NAMES:
            for mode in MODES:
                def feature(s,indices):
                    ix=indices[str(s['id'])] if name.startswith('M2') else range(len(s['turns']))
                    turns=c.subset(s,mode,ix)
                    if name=='length_only_full': return [len(turns),sum(len(t.split()) for w,t in turns),sum(len(t) for w,t in turns)]
                    text=c.render_lr(s,mode,ix,marked=name=='M2_matched_marked')
                    return c.CLINICAL.sub(' ',text) if name=='clinical_ablation_full' else text
                model=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight='balanced',max_iter=2000,random_state=42)) if name=='length_only_full' else c.lr()
                model.fit([feature(s,trseg) for s in train],[s['label'] for s in train]); x=[feature(s,seg) for s in test]
                for s,p,v in zip(test,model.predict(x),model.predict_proba(x)[:,1]): rows.append(dict(condition=name,mode=mode,id=s['id'],prediction=int(p),probability=float(v)))
                print(name,mode,'predicted',len(test),flush=True)
        write(lrpath,rows); return
    if a.stage=='qwen':
        import torch
        from transformers import AutoProcessor,Qwen3_5ForConditionalGeneration
        by=load_q(); proc=AutoProcessor.from_pretrained(m.MODEL,local_files_only=True)
        model=Qwen3_5ForConditionalGeneration.from_pretrained(m.MODEL,dtype=torch.bfloat16,device_map={'':0},local_files_only=True); model.eval()
        for name in Q_NAMES:
            for mode in MODES:
                for s in test:
                    k=(name,mode,s['id'])
                    if k in by: continue
                    batch=c.encode(proc,prompt(m,name),doc(m,s,seg[str(s['id'])],name,mode)); n=int(batch['input_ids'].shape[-1]); require(n==lengths[f'{name}/{mode}/{s["id"]}'],'Input length changed')
                    with torch.inference_mode():
                        kwargs=dict(do_sample=False,max_new_tokens=GEN)
                        if name!='M3_original': kwargs['num_beams']=1
                        result=model.generate(**batch.to(model.device),**kwargs)
                    raw=proc.decode(result[0][n:],skip_special_tokens=True)
                    score=None if name.startswith('B') else m.extract_score(raw); pred=b.parse(raw) if score is None else int(score>=10)
                    r=dict(condition=name,mode=mode,id=s['id'],prediction=pred,score=score,raw=raw,input_tokens=n)
                    with qp.open('a') as f: f.write(json.dumps(r,ensure_ascii=False)+'\n'); f.flush()
                    by[k]=r; print(name,mode,s['id'],'done',flush=True)
        require(set(by)==expected(Q_NAMES),'Incomplete Qwen predictions'); return
    lrrows=read(lrpath); lrby={key(r):r for r in lrrows}; qby=load_q()
    require(len(lrby)==len(lrrows) and set(lrby)==expected(LR_NAMES) and set(qby)==expected(Q_NAMES),'Incomplete predictions')
    for r in lrrows: require(r['prediction'] in (0,1) and 0<=r['probability']<=1,'Invalid LR prediction')
    locked={p.name:sha(p) for p in (cp,sp,lp,lrpath,qp)}
    if a.stage=='lock':
        if lock.exists(): require(read(lock)==locked,'Lock mismatch')
        else: write(lock,locked)
        print('LOCKED',json.dumps(locked,indent=2)); return
    require(lock.exists() and read(lock)==locked,'Prediction lock missing or changed')
    # Only this stage accesses Test split CSVs; check official roster and label consistency.
    official={int(float(r['Participant_ID'])) for r in m.read_table(TEST/'test_split_Depression_AVEC2017.csv')}
    require(official==set(cfg['test_ids']),'Official roster differs from frozen directory roster')
    labels={}
    for r in m.read_table(a.labels):
        norm={''.join(ch for ch in k.lower() if ch.isalnum()):v for k,v in r.items()}
        pid=int(float(norm['participantid'])); score=int(float(norm['phq8score'])); label=int(float(norm['phq8binary']))
        require(pid not in labels and 0<=score<=24 and label in (0,1),'Bad label row')
        labels[pid]=(label,score)
    require(set(labels)==official,'Label file is not exactly official Test cohort')
    mismatches=[i for i,(y,s) in labels.items() if y!=int(s>=10)]
    require(not mismatches,f'Test binary/score disagreement {mismatches}; stop and disclose; no automatic correction')
    ids=cfg['common_ids']; y=[labels[i][0] for i in ids]; truth=[labels[i][1] for i in ids]; require(set(y)=={0,1},'Both classes required for AUROC')
    by={**lrby,**qby}; metrics={}; joined=[]
    for name in NAMES:
        for mode in MODES:
            rows=[by[name,mode,i] for i in ids]; p=[r['prediction'] for r in rows]
            prob=[r['probability'] for r in rows] if name in LR_NAMES else [r['score'] for r in rows] if name.startswith('M') else None
            scores=[r['score'] for r in rows] if name in Q_NAMES and name.startswith('M') else None
            metrics[f'{name}/{mode}']=c.metrics(y,p,prob=prob,scores=scores,truth_scores=truth if scores is not None else None)
            joined.extend(dict(r,true_binary=labels[r['id']][0],true_score=labels[r['id']][1]) for r in rows)
    # Stratified participant-paired bootstrap: retain each class size; same indices for all conditions.
    from sklearn.metrics import f1_score,roc_auc_score
    import numpy as np
    strata=[[j for j,v in enumerate(y) if v==z] for z in (0,1)]; rng=random.Random(SEED)
    specs={}
    for name in ('M1_original_full','M5_full_neutral','B5_full_binary'):
        specs[f'{name}:ellie-minus-participant']=[(1,name,'ellie'),(-1,name,'participant')]
        specs[f'{name}:full-minus-participant']=[(1,name,'full'),(-1,name,'participant')]
    for name in ('M5_full_neutral','B5_full_binary'):
        specs[f'{name}-minus-M1:ellie-minus-participant interaction']=[(1,name,'ellie'),(-1,name,'participant'),(-1,'M1_original_full','ellie'),(1,'M1_original_full','participant')]
    def calc(terms,ix,metric):
        yy=[y[j] for j in ix]; value=0
        for sign,name,mode in terms:
            rows=[by[name,mode,ids[j]] for j in ix]
            if metric=='macro_f1': v=f1_score(yy,[r['prediction'] for r in rows],labels=[0,1],average='macro',zero_division=0)
            else: v=roc_auc_score(yy,[r['probability'] if name in LR_NAMES else r['score'] for r in rows])
            value+=sign*v
        return float(value)
    tasks={(k,metric):terms for k,terms in specs.items() for metric in ('macro_f1','auroc') if metric=='macro_f1' or all(not name.startswith('B') for _,name,_ in terms)}
    draws={k:[] for k in tasks}
    for _ in range(BOOT):
        ix=[rng.choice(g) for g in strata for j in g]
        for k,terms in tasks.items(): draws[k].append(calc(terms,ix,k[1]))
    contrasts={}
    for k,terms in tasks.items(): contrasts[' / '.join(k)]=dict(delta=calc(terms,list(range(len(ids))),k[1]),ci95=[float(x) for x in np.percentile(draws[k],[2.5,97.5])])
    report=dict(n=len(ids),positives=sum(y),excluded=cfg['excluded_missing_speaker'],label_sha256=sha(a.labels),prediction_lock=locked,metrics=metrics,paired_stratified_bootstrap=contrasts,bootstrap_note='95% percentile intervals, descriptive, not multiplicity-adjusted')
    write(out/'test_metrics.json',report); write(out/'test_subject_predictions.json',joined); print(json.dumps(report,indent=2))

if __name__=='__main__': main()
