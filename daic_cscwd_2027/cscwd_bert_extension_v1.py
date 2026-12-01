#!/usr/bin/env python3
"""Post-hoc BERT comparison, using frozen CSCWD M1 inputs.
Run alongside cscwd_traditional_extension_v1.py. No test labels at predict-test.
No model updates, no tuning, no truncation, no modifications of original runs.
"""
import argparse
import csv
import hashlib
import importlib.metadata as md
from pathlib import Path
import numpy as np
import cscwd_traditional_extension_v1 as ext

HERE = Path(__file__).resolve().parent
MODEL = Path('/root/autodl-tmp/models/bert-base-uncased')
OUT = HERE / 'bert_extension_v1'
MODES = ext.MODES
NAMES = ('LR','LinearSVM','RandomForest')
MAX_TOKENS = 512
BATCH_CHUNKS = 16
DIM = 768
NOTE = ('Post-hoc comparison designed after primary Test outcomes were known. '
        'Frozen BERT document representations; no task instruction, no fine-tuning, '
        'no hyperparameter selection. Same complete M1 text inputs. '
        'Report all specified classifiers/views if included. Not independent confirmation.')
require, read, write, sha = ext.require, ext.read, ext.write, ext.sha


def fingerprint_model(path):
    require(path.is_dir() and (path/'config.json').is_file(), f'Model missing: {path}')
    files = sorted(p for p in path.rglob('*') if p.is_file() and not any(x.startswith('.') for x in p.relative_to(path).parts))
    weights = [p for p in files if p.suffix == '.safetensors' or p.name.startswith('pytorch_model') and p.suffix == '.bin']
    require(bool(weights), 'No local model weights found')
    result = {}
    for p in files:
        if p.suffix not in ('.json','.safetensors','.bin','.txt','.model','.tiktoken','.py'): continue
        h=hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda: f.read(8*1024*1024), b''): h.update(chunk)
        result[str(p.relative_to(path))]=h.hexdigest()
    return result


def matrix_check(x,n):
    require(x.shape == (n,DIM) and np.isfinite(x).all(), f'Bad embedding matrix {x.shape}')
    require(np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-4), 'Embeddings not unit-normalized')


def chunks(ids, width):
    require(width > 0 and bool(ids), 'Empty token sequence or invalid chunk width')
    return [ids[i:i+width] for i in range(0,len(ids),width)]


def encode(c, subjects, tok, model, device):
    import torch
    import torch.nn.functional as F
    limit=min(MAX_TOKENS,int(model.config.max_position_embeddings))
    require(tok.num_special_tokens_to_add(pair=False)==2 and tok.cls_token_id is not None and tok.sep_token_id is not None, 'Expected BERT CLS/SEP tokens')
    width=limit-2
    data={}; lengths={}
    for mode in MODES:
        vec=[]
        for s in subjects:
            doc=c.render_lr(s,mode,range(len(s['turns'])))
            require(bool(doc.strip()), f'Empty text {s["id"]}/{mode}')
            ids=tok(doc,add_special_tokens=False,truncation=False,verbose=False)['input_ids']
            pieces=chunks(ids,width)
            total=torch.zeros(DIM,device=device,dtype=torch.float32); count=0
            for i in range(0,len(pieces),BATCH_CHUNKS):
                examples=[dict(input_ids=[tok.cls_token_id]+q+[tok.sep_token_id],attention_mask=[1]*(len(q)+2),special_tokens_mask=[1]+[0]*len(q)+[1]) for q in pieces[i:i+BATCH_CHUNKS]]
                batch=tok.pad(examples,padding=True,return_tensors='pt')
                special=batch.pop('special_tokens_mask').to(device)
                batch={k:v.to(device) for k,v in batch.items()}
                keep=batch['attention_mask'].bool() & ~special.bool()
                require(batch['input_ids'].shape[1]<=limit,'Chunk exceeds BERT context')
                with torch.inference_mode():
                    h=model(**batch).last_hidden_state.float()
                    total += (h*keep.unsqueeze(-1)).sum(dim=(0,1))
                    count += int(keep.sum().item())
                del h,batch,keep,special
            require(count==len(ids),f'Token coverage mismatch {s["id"]}/{mode}')
            z=F.normalize(total/count,p=2,dim=0).cpu().numpy()
            vec.append(z); lengths[f'{s["id"]}/{mode}']=dict(content_tokens=len(ids),chunks=len(pieces),encoded_content_tokens=count)
        data[mode]=np.stack(vec).astype(np.float32); matrix_check(data[mode],len(subjects))
        print(f'Encoded {mode}: {len(subjects)} subjects',flush=True)
    return data,lengths


def predict(train_x,y,target_x,target_ids):
    rows=[]
    for mode in MODES:
        matrix_check(train_x[mode],len(y)); matrix_check(target_x[mode],len(target_ids))
        for name in NAMES:
            clf=ext.models()[name]; clf.fit(train_x[mode],y)
            require(list(clf.classes_)==[0,1], 'Unexpected class order')
            pred=clf.predict(target_x[mode]); score=clf.decision_function(target_x[mode]) if name=='LinearSVM' else clf.predict_proba(target_x[mode])[:,1]
            require(np.isfinite(score).all(), 'Non-finite score')
            for i,p,v in zip(target_ids,pred,score):
                rows.append(dict(model=name,mode=mode,id=int(i),prediction=int(p),score=float(v),score_type='decision_margin' if name=='LinearSVM' else 'positive_class_probability'))
    return rows


def evaluate(rows,labels):
    by={(r['model'],r['mode'],r['id']):r for r in rows}
    require(len(by)==len(rows) and set(by)=={(n,v,i) for n in NAMES for v in MODES for i in labels},'Bad prediction grid')
    report={}
    for n in NAMES:
        for v in MODES:
            rr=[by[n,v,i] for i in sorted(labels)]
            report[f'{n}/{v}']=ext.metrics([labels[r['id']] for r in rr],[r['prediction'] for r in rr],[r['score'] for r in rr])
    return report


def output(out,rows,labels):
    report=evaluate(rows,labels)
    require(not any((out/n).exists() for n in ('metrics.json','metrics.csv','subject_predictions.json')), 'Already evaluated')
    write(out/'metrics.json',dict(note=NOTE,metrics=report))
    write(out/'subject_predictions.json',[dict(r,true_binary=labels[r['id']]) for r in rows])
    with (out/'metrics.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['model','view','n','accuracy','macro_f1','positive_f1','auroc','tn','fp','fn','tp'])
        for k,r in report.items(): w.writerow([*k.split('/'),r['n'],r['accuracy'],r['macro_f1'],r['positive_f1'],r['auroc'],*sum(r['confusion_matrix'],[])])
    print('\nMODEL                 P MF1   E MF1   F MF1   P AUC   E AUC   F AUC   E-P MF1')
    for n in NAMES:
        a=[report[f'{n}/{v}']['macro_f1'] for v in MODES]; b=[report[f'{n}/{v}']['auroc'] for v in MODES]
        print(f'{n:20s} '+' '.join(f'{z:7.4f}' for z in a+b+[a[1]-a[0]]))
    print('Saved:',out,flush=True)


def self_test():
    require(chunks(list(range(1021)),510)==[list(range(510)),list(range(510,1020)),[1020]],'Chunk self-test failed')
    rng=np.random.default_rng(42); y=[0,0,0,1,1,1]; ii=list(range(6))
    xx={v:rng.normal(size=(6,DIM)).astype(np.float32) for v in MODES}
    xx={v:x/np.linalg.norm(x,axis=1,keepdims=True) for v,x in xx.items()}
    rows=predict(xx,y,xx,ii); report=evaluate(rows,dict(zip(ii,y)))
    require(len(report)==9 and all(r['n']==6 for r in report.values()),'Self-test failed')
    print('SELF-TEST OK: 3 classifiers, 3 views, 768-d vectors, continuous AUROC. No real data/model read.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=['self-test','dev','predict-test','evaluate-test'])
    a=p.parse_args()
    if a.stage=='self-test': return self_test()
    import cscwd_control_v1 as c
    out=OUT/('dev' if a.stage=='dev' else 'test')
    if a.stage=='evaluate-test':
        base,cfg=ext.frozen(c); lock=read(out/'prediction_lock.json')
        require(lock=={n:sha(out/n) for n in ('config.json','predictions.json')}, 'Prediction lock mismatch')
        conf=read(out/'config.json')
        require(conf['script_sha256']==sha(__file__) and conf['extension_sha256']==sha(ext.__file__) and conf['frozen_config_sha256']==sha(base/'config.json'),'Configuration changed')
        labels=ext.audit_labels(base,cfg); require(set(conf['target_ids'])==set(labels),'Test cohort mismatch')
        return output(out,read(out/'predictions.json'),labels)
    require(not out.exists(),f'Output exists: {out}; refusing overwrite')
    m,d,train=ext.load_train_dev(c)
    if a.stage=='dev': target=ext.load_dev(m,d,train)
    else:
        base,cfg=ext.frozen(c); target=ext.load_test(c,m,cfg,train,d)
    import torch
    from transformers import AutoTokenizer,AutoModel
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA with BF16 required')
    device=torch.device('cuda:0'); model_hashes=fingerprint_model(MODEL)
    conf=dict(note=NOTE,script_sha256=sha(__file__),extension_sha256=sha(ext.__file__),control_sha256=sha(c.__file__),source_sha256=sha(c.SOURCE),model=str(MODEL),model_hashes=model_hashes,dtype='bfloat16',pooling='mean of all content-token final hidden states across nonoverlapping chunks, L2 normalized',max_tokens=MAX_TOKENS,dim=DIM,instruction=None,rendering='Exact M1 rendering, nonoverlapping chunks, no document truncation',chunk_batch=BATCH_CHUNKS,chunk_policy='512 minus special tokens; no overlap; exclude padding and special tokens',train_ids=[s['id'] for s in train],train_hashes={str(s['id']):s['file_hash'] for s in train},train_labels={str(s['id']):s['label'] for s in train},target_ids=[s['id'] for s in target],target_hashes={str(s['id']):s['file_hash'] for s in target},models={n:ext.models()[n].get_params(deep=False) for n in NAMES},versions={n:md.version(n) for n in ('torch','transformers','scikit-learn','numpy')})
    if a.stage=='predict-test': conf['frozen_config_sha256']=sha(base/'config.json')
    tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,padding_side='right')
    model=AutoModel.from_pretrained(str(MODEL),local_files_only=True,torch_dtype=torch.bfloat16).to(device).eval()
    require(model.config.model_type=='bert' and int(model.config.hidden_size)==DIM, 'Unexpected model type or dimension')
    model.requires_grad_(False)
    train_x,tl=encode(c,train,tok,model,device); x,xl=encode(c,target,tok,model,device)
    conf['train_token_lengths']=tl; conf['target_token_lengths']=xl
    rows=predict(train_x,[s['label'] for s in train],x,[s['id'] for s in target])
    out.mkdir(parents=True,exist_ok=False)
    write(out/'config.json',conf); write(out/'predictions.json',rows)
    np.savez_compressed(out/'embeddings.npz',train_ids=conf['train_ids'],target_ids=conf['target_ids'],**{f'train_{v}':train_x[v] for v in MODES},**{f'target_{v}':x[v] for v in MODES})
    write(out/'prediction_lock.json',{n:sha(out/n) for n in ('config.json','predictions.json')})
    if a.stage=='dev': output(out,rows,{s['id']:s['label'] for s in target})
    else: print('Test predictions locked. No Test outcomes read. Saved:',out,flush=True)

if __name__=='__main__': main()
