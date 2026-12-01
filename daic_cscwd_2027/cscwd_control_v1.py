#!/usr/bin/env python3
"""Dev-only CSCWD controlled comparison; never reads Test. Run in qwen35_env."""
import argparse, csv, hashlib, importlib.util, json, re, sys
from pathlib import Path
from collections import Counter
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, mean_absolute_error, roc_auc_score

ROOT=Path('/root/autodl-tmp')
SOURCE=ROOT/'daic_cogsci_probes/qwen_three_modes.py'
MODES=('participant','ellie','full')
NEUTRAL='''You are a research assistant estimating the PHQ-8 total score from a clinical interview excerpt.
PHQ-8 concerns eight symptoms over the past two weeks: diminished interest, low mood, sleep change, fatigue, appetite change, negative self-evaluation, concentration problems, and psychomotor change.
Use the available interview information to estimate the PHQ-8 total score. Do not invent missing information. Do not use participant identifiers or memorized labels. Estimate a score, not a clinical diagnosis.
Return only a JSON object with exactly one integer field named "phq8_score", whose value is between 0 and 24.'''
# Fixed illustrative symptom vocabulary, not selected using Dev outcomes.
CLINICAL=re.compile(r'\b(?:depress\w*|anhedoni\w*|suicid\w*|sad\w*|sleep\w*|insomni\w*|fatigu\w*|tired\w*|appetit\w*|worthless\w*|guilt\w*|concentrat\w*|psychomotor\w*|hopeless\w*|interest\w*|energy|energies|therap\w*|diagnos\w*|medicat\w*)\b',re.I)

def load_original():
    spec=importlib.util.spec_from_file_location('original_three_modes',SOURCE)
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    assert m.MAX_INPUT_TOKENS==1536 and tuple(m.MODES)==MODES
    saved=json.loads((m.OUT/'metrics_common_dev.json').read_text())
    assert saved['prompt']==m.PROMPT and saved['token_budget']==1536
    return m

def load_train(m):
    rows=[]
    for r in m.read_table(ROOT/'DAIC-WOZ/train_split_Depression_AVEC2017.csv'):
        pid=int(float(r['Participant_ID'])); score=int(float(r['PHQ8_Score'])); label=int(float(r['PHQ8_Binary']))
        assert 0<=score<=24
        if label!=int(score>=10): assert (pid,score,label)==(409,10,0)
        p=ROOT/'DAIC-train'/f'{pid}_P/{pid}_TRANSCRIPT.csv'
        turns=[(r['speaker'].strip().lower(),r['value'].strip()) for r in m.read_table(p) if r['speaker'].strip().lower() in MODES[:2] and r['value'].strip()]
        rows.append(dict(id=pid,score=score,label=int(score>=10),turns=turns,file_hash=hashlib.sha256(p.read_bytes()).hexdigest()))
    assert len(rows)==len({r['id'] for r in rows})==107
    return rows

def subset(s,mode,ids):
    return [(w,t) for i in ids for w,t in [s['turns'][i]] if mode=='full' or w==mode]

def render_lr(s,mode,ids,marked=False):
    return '\n'.join((f'{w.title()}: ' if marked or mode=='full' else '')+t for w,t in subset(s,mode,ids))

def lr():
    return make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=15000,sublinear_tf=True),LogisticRegression(C=1,class_weight='balanced',max_iter=2000,random_state=42))

def metrics(y,p,prob=None,scores=None,truth_scores=None):
    d=dict(n=len(y),macro_f1=f1_score(y,p,labels=[0,1],average='macro',zero_division=0),positive_f1=f1_score(y,p,zero_division=0),accuracy=accuracy_score(y,p),confusion_matrix=confusion_matrix(y,p,labels=[0,1]).tolist())
    if prob is not None: d['auroc']=roc_auc_score(y,prob)
    if scores is not None: d['mae']=mean_absolute_error(truth_scores,scores)
    return d

def write(p,x): p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def encode(proc,prompt,doc):
    return proc.apply_chat_template([{'role':'system','content':prompt},{'role':'user','content':doc}],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=True,return_tensors='pt')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--stage',choices=['prepare','lr','qwen'],required=True); ap.add_argument('--full-limit',type=int,default=32768); a=ap.parse_args()
    m=load_original(); train=load_train(m); dev_all=m.read_dev(); dev=[s for s in dev_all if any(w=='ellie' for w,t in s['turns'])]
    assert len(dev)==33 and {s['id'] for s in dev_all}-{s['id'] for s in dev}=={451,458}
    assert not {s['id'] for s in train}&{s['id'] for s in dev_all}
    a.out.mkdir(parents=True,exist_ok=True)
    config=dict(source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),original_prompt=m.PROMPT,neutral_prompt=NEUTRAL,clinical_regex=CLINICAL.pattern,full_limit=a.full_limit,model=str(m.MODEL),data_hashes={str(s['id']):s['file_hash'] for s in train+dev},train_labels={str(s['id']):s['label'] for s in train},dev_labels={str(s['id']):[s['label'],s['score']] for s in dev},script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    cp=a.out/'config.json'
    if cp.exists(): assert json.loads(cp.read_text())==config,'Configuration changed; choose a new output directory'
    else: write(cp,config)
    sp=a.out/'segments.json'
    if a.stage=='prepare':
        from transformers import AutoProcessor
        proc=AutoProcessor.from_pretrained(m.MODEL,local_files_only=True)
        seg={}
        for s in train+dev:
            ids,_=m.prepare_inputs(proc,s['turns']); seg[str(s['id'])]=ids
            if s in dev:
                for mode in MODES:
                    doc=m.render(s['turns'],ids,mode)
                    n=encode(proc,NEUTRAL,doc)['input_ids'].shape[-1]
                    if n>1536: raise RuntimeError(f'Neutral exceeds matched budget: {s["id"]} {mode} {n}')
                    if not subset(s,mode,ids): raise RuntimeError(f'Empty matched input: {s["id"]} {mode}')
            print('Prepared',s['id'],len(ids),flush=True)
        write(sp,seg); return
    seg=json.loads(sp.read_text()); assert set(seg)==set(config['data_hashes'])
    y=[s['label'] for s in dev]; records=[]; report={}
    def save(name,mode,p,prob=None,scores=None):
        key=f'{name}/{mode}'; report[key]=metrics(y,p,prob,scores,[s['score'] for s in dev]); print(key,report[key],flush=True)
        for i,s in enumerate(dev): records.append(dict(condition=name,mode=mode,id=s['id'],label=y[i],prediction=int(p[i]),probability=None if prob is None else float(prob[i]),score=None if scores is None else int(scores[i])))
    if a.stage=='lr':
        for name in ['M1_original_full','M2_matched','M2_matched_marked','length_only_full','clinical_ablation_full']:
            for mode in MODES:
                def features(s):
                    ids=seg[str(s['id'])] if name.startswith('M2') else range(len(s['turns']))
                    turns=subset(s,mode,ids)
                    if name=='length_only_full': return [len(turns),sum(len(t.split()) for w,t in turns),sum(len(t) for w,t in turns)]
                    text=render_lr(s,mode,ids,marked=name=='M2_matched_marked')
                    return CLINICAL.sub(' ',text) if name=='clinical_ablation_full' else text
                model=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight='balanced',max_iter=2000,random_state=42)) if name=='length_only_full' else lr()
                model.fit([features(s) for s in train],[s['label'] for s in train]); x=[features(s) for s in dev]
                save(name,mode,model.predict(x).tolist(),model.predict_proba(x)[:,1].tolist())
    else:
        import torch
        from transformers import AutoProcessor,Qwen3_5ForConditionalGeneration
        proc=AutoProcessor.from_pretrained(m.MODEL,local_files_only=True)
        # Full means no omitted turns, not a longer truncated excerpt.
        lengths={}
        for s in dev:
            for mode in MODES:
                doc='Chronologically ordered interview turns follow.\n'+'\n'.join(f'{w.title()}: {t}' for w,t in subset(s,mode,range(len(s['turns']))))
                n=int(encode(proc,NEUTRAL,doc)['input_ids'].shape[-1]); lengths[f'{s["id"]}/{mode}']=n
        write(a.out/'full_input_lengths.json',lengths)
        full_ok=max(lengths.values())<=a.full_limit
        if not full_ok: print('M5 skipped for entire cohort: full input exceeds configured limit; no truncation.',flush=True)
        model=Qwen3_5ForConditionalGeneration.from_pretrained(m.MODEL,dtype=torch.bfloat16,device_map={'':0},local_files_only=True); model.eval()
        cachepath=a.out/'qwen_predictions_incremental.jsonl'; cache={}
        if cachepath.exists():
            for line in cachepath.read_text().splitlines():
                r=json.loads(line); k=(r['condition'],r['mode'],r['id']); assert k not in cache; cache[k]=r['score']
        for name in ['M4_matched_neutral']+(['M5_full_neutral'] if full_ok else []):
            for mode in MODES:
                scores=[]
                for s in dev:
                    k=(name,mode,s['id'])
                    if k in cache: score=cache[k]
                    else:
                        if name.startswith('M4'): doc=m.render(s['turns'],seg[str(s['id'])],mode)
                        else: doc='Chronologically ordered interview turns follow.\n'+'\n'.join(f'{w.title()}: {t}' for w,t in subset(s,mode,range(len(s['turns']))))
                        batch=encode(proc,NEUTRAL,doc); n=int(batch['input_ids'].shape[-1])
                        with torch.inference_mode(): out=model.generate(**batch.to(model.device),do_sample=False,num_beams=1,max_new_tokens=96)
                        raw=proc.decode(out[0][n:],skip_special_tokens=True)
                        try: score=m.extract_score(raw)
                        except Exception as e: raise RuntimeError(f'Invalid output {k}: {raw!r}') from e
                        with cachepath.open('a') as f: f.write(json.dumps(dict(condition=name,mode=mode,id=s['id'],score=score,input_tokens=n,raw=raw))+'\n')
                    scores.append(score); print(name,mode,s['id'],score,flush=True)
                save(name,mode,[int(x>=10) for x in scores],scores=scores)
    write(a.out/f'{a.stage}_metrics.json',report); write(a.out/f'{a.stage}_subject_predictions.json',records)

if __name__=='__main__': main()
