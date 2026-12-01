#!/usr/bin/env python3
"""Dev-only direct binary control and retrospective score AUROC. No Test access."""
import argparse, hashlib, json
from pathlib import Path
import cscwd_control_v1 as c
from sklearn.metrics import roc_auc_score

PROMPT='''You are a research assistant predicting whether a person's PHQ-8 total score is at least 10 from a clinical interview excerpt.
PHQ-8 concerns eight symptoms over the past two weeks: diminished interest, low mood, sleep change, fatigue, appetite change, negative self-evaluation, concentration problems, and psychomotor change.
Use the available interview information to predict whether the PHQ-8 total score is at least 10. Do not invent missing information. Do not use participant identifiers or memorized labels. Predict the questionnaire threshold group, not a clinical diagnosis.
Return only a JSON object with exactly one integer field named "phq8_binary", whose value is 0 for a score below 10 or 1 for a score of at least 10.'''

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def parse(raw):
    x=json.loads(raw.strip())
    if not isinstance(x,dict) or set(x)!={'phq8_binary'} or type(x['phq8_binary']) is not int or x['phq8_binary'] not in (0,1):
        raise ValueError(f'Invalid binary output: {raw!r}')
    return x['phq8_binary']

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--prior',type=Path,default=Path('dev_control_v1')); ap.add_argument('--out',type=Path,default=Path('dev_binary_v1')); ap.add_argument('--stage',choices=['audit','run'],required=True); a=ap.parse_args()
    m=c.load_original(); dev=[s for s in m.read_dev() if any(w=='ellie' for w,t in s['turns'])]; assert len(dev)==33
    cfg=json.loads((a.prior/'config.json').read_text()); seg=json.loads((a.prior/'segments.json').read_text()); assert cfg['source_sha256']==sha(c.SOURCE) and cfg['neutral_prompt']==c.NEUTRAL and cfg['script_sha256']==sha(Path(c.__file__)) and cfg['model']==str(m.MODEL)
    for s in dev:
        assert cfg['data_hashes'][str(s['id'])]==s['file_hash'] and cfg['dev_labels'][str(s['id'])]==[s['label'],s['score']]
        ids=seg[str(s['id'])]; assert ids==sorted(set(ids)) and all(0<=i<len(s['turns']) for i in ids)
    y=[s['label'] for s in dev]; ids=[s['id'] for s in dev]
    a.out.mkdir(parents=True,exist_ok=True)
    run_cfg=dict(prompt=PROMPT,prior_config=sha(a.prior/'config.json'),segments=sha(a.prior/'segments.json'),source=sha(c.SOURCE),script=sha(Path(__file__)),subjects=ids,model=str(m.MODEL),full_limit=cfg['full_limit'],max_new_tokens=96,thinking=False,do_sample=False,num_beams=1)
    cp=a.out/'config.json'
    if cp.exists(): assert json.loads(cp.read_text())==run_cfg,'Config mismatch: use fresh --out'
    else: c.write(cp,run_cfg)
    scores_report={}
    def audit(name,rows):
        by={}
        for r in rows:
            k=(r['mode'],int(r['id'])); assert k not in by; by[k]=r
        assert set(by)=={(mode,i) for mode in c.MODES for i in ids}
        for mode in c.MODES:
            scores=[]
            for s in dev:
                r=by[mode,s['id']]; assert int(r['label'])==s['label']; v=r.get('score') if 'condition' in r else r['pred_score']; assert type(v) is int and 0<=v<=24; scores.append(v)
            d=c.metrics(y,[int(v>=10) for v in scores],prob=scores,scores=scores,truth_scores=[s['score'] for s in dev]); d['unique_scores']=sorted(set(scores)); scores_report[f'{name}/{mode}']=d
    rows=json.loads((a.prior/'qwen_subject_predictions.json').read_text());
    for name in ['M4_matched_neutral','M5_full_neutral']: audit(name,[r for r in rows if r['condition']==name])
    historical=[json.loads(l) for l in (m.OUT/'predictions.jsonl').read_text().splitlines() if l.strip()]
    for r in historical:
        s=next(s for s in dev if s['id']==r['id']); assert r['file_hash']==s['file_hash']
    audit('M3_original',historical)
    c.write(a.out/'score_auroc.json',scores_report); print(json.dumps(scores_report,indent=2),flush=True)
    if a.stage=='audit': return
    import torch
    from transformers import AutoProcessor,Qwen3_5ForConditionalGeneration
    proc=AutoProcessor.from_pretrained(m.MODEL,local_files_only=True)
    def doc(s,name,mode):
        if name=='B4_matched_binary': return m.render(s['turns'],seg[str(s['id'])],mode)
        return 'Chronologically ordered interview turns follow.\n'+'\n'.join(f'{w.title()}: {t}' for w,t in c.subset(s,mode,range(len(s['turns']))))
    names=['B4_matched_binary','B5_full_binary']; lengths={}
    for name in names:
        for mode in c.MODES:
            for s in dev:
                n=int(c.encode(proc,PROMPT,doc(s,name,mode))['input_ids'].shape[-1]); lengths[f'{name}/{mode}/{s["id"]}']=n
                # Preserve exact text even if the new instruction changes token count.
                if n>cfg['full_limit']: raise RuntimeError(f'Input exceeds full limit: {name} {mode} {s["id"]} {n}')
    c.write(a.out/'input_lengths.json',lengths)
    print('Max matched input tokens:',max(v for k,v in lengths.items() if k.startswith('B4')),flush=True)
    model=Qwen3_5ForConditionalGeneration.from_pretrained(m.MODEL,dtype=torch.bfloat16,device_map={'':0},local_files_only=True); model.eval()
    cache={}; path=a.out/'predictions.jsonl'; expected={(name,mode,i) for name in names for mode in c.MODES for i in ids}
    if path.exists():
        for line in path.read_text().splitlines():
            r=json.loads(line); k=(r['condition'],r['mode'],r['id']); assert k in expected and k not in cache and parse(r['raw'])==r['prediction']; cache[k]=r
    report={}
    for name in names:
        for mode in c.MODES:
            p=[]
            for s in dev:
                k=(name,mode,s['id'])
                if k not in cache:
                    batch=c.encode(proc,PROMPT,doc(s,name,mode)); n=int(batch['input_ids'].shape[-1]); assert n==lengths[f'{name}/{mode}/{s["id"]}']
                    with torch.inference_mode(): out=model.generate(**batch.to(model.device),do_sample=False,num_beams=1,max_new_tokens=96)
                    raw=proc.decode(out[0][n:],skip_special_tokens=True); pred=parse(raw)
                    r=dict(condition=name,mode=mode,id=s['id'],prediction=pred,raw=raw,input_tokens=n)
                    with path.open('a') as f: f.write(json.dumps(r)+'\n'); f.flush()
                    cache[k]=r
                p.append(cache[k]['prediction']); print(name,mode,s['id'],p[-1],flush=True)
            report[f'{name}/{mode}']=c.metrics(y,p); print(name,mode,report[f'{name}/{mode}'],flush=True)
    assert set(cache)==expected
    c.write(a.out/'binary_metrics.json',report)

if __name__=='__main__': main()
