#!/usr/bin/env python3
"""Post-hoc classical classifier robustness check; never changes frozen files.
Run next to cscwd_control_v1.py in the CSCWD project, using its original env.
Stages: self-test, dev, predict-test, evaluate-test. No GPU inference.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from collections import Counter
import importlib.metadata as md

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, confusion_matrix

HERE = Path(__file__).resolve().parent
MODES = ('participant', 'ellie', 'full')
NAMES = ('LR', 'LinearSVM', 'MultinomialNB', 'RandomForest')
SEED = 42
FROZEN_CONFIG_SHA = '39ab023498e90588de94fcc98fbc545a9f41ab31e977c75f0b562075b6ba379b'
FROZEN_LABEL_SHA = '66640def4bb104b62c4030453f7ef617441439247f1a99dbb83fa6c15271156b'
FROZEN_LR_SHA = '569c6744ff36df6f151fd7501736ef55c50727c2eda4416ff0ccb179839cfea5'
NOTE = ('Post-hoc robustness analysis designed after primary Test results were known; '
        'not an independent confirmatory test. No hyperparameter/threshold selection. '
        'Report all specified classifiers and views if included.')


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def write(p, obj):
    p = Path(p)
    require(not p.exists(), f'Refusing to overwrite {p}')
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(tmp, p)


def models():
    # Hyperparameters fixed before running this extension, never selected on Dev/Test.
    return {
        'LR': LogisticRegression(C=1, class_weight='balanced', max_iter=2000, random_state=SEED),
        'LinearSVM': LinearSVC(C=1, class_weight='balanced', max_iter=10000, dual=True, random_state=SEED),
        'MultinomialNB': MultinomialNB(alpha=1.0, fit_prior=False),
        'RandomForest': RandomForestClassifier(n_estimators=300, max_features='sqrt',
                                               class_weight='balanced', random_state=SEED, n_jobs=4),
    }


def vectorizer():
    return TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=15000, sublinear_tf=True)


def model_config():
    return {n: m.get_params(deep=False) for n,m in models().items()}


def fit_predict(name, train_x, train_y, x):
    model = make_pipeline(vectorizer(), models()[name])
    model.fit(train_x, train_y)
    clf = model.steps[-1][1]
    require(list(clf.classes_) == [0,1], 'Unexpected class order')
    pred = model.predict(x)
    if name == 'LinearSVM':
        score = model.decision_function(x)
        kind = 'decision_margin'
    else:
        score = model.predict_proba(x)[:,1]
        kind = 'positive_class_probability'
    require(len(pred)==len(score)==len(x) and np.isfinite(score).all(), 'Invalid predictions')
    return pred.tolist(), score.tolist(), kind


def metrics(y, pred, score):
    require(set(y)=={0,1}, 'Need both classes for AUROC')
    return dict(n=len(y), macro_f1=float(f1_score(y,pred,labels=[0,1],average='macro',zero_division=0)),
                positive_f1=float(f1_score(y,pred,zero_division=0)),
                accuracy=float(accuracy_score(y,pred)), auroc=float(roc_auc_score(y,score)),
                confusion_matrix=confusion_matrix(y,pred,labels=[0,1]).tolist())


def ids(rows):
    return {s['id'] for s in rows}


def cohort(rows, n, npos=None):
    require(len(rows)==len(ids(rows))==n, f'Expected {n} distinct subjects')
    if npos is not None:
        require(sum(s['label'] for s in rows)==npos, 'Unexpected class counts')


def load_train_dev(c):
    m=c.load_original()
    d=read(HERE/'dev_control_v1/config.json')
    require(d['script_sha256']==sha(c.__file__) and d['source_sha256']==sha(c.SOURCE), 'Original code changed')
    train=c.load_train(m)
    cohort(train,107,31)
    for s in train:
        k=str(s['id'])
        require(d['data_hashes'][k]==s['file_hash'] and d['train_labels'][k]==s['label'], f'Train changed: {k}')
    return m, d, train


def load_dev(m,d,train):
    all_dev=m.read_dev()
    dev=[s for s in all_dev if all(any(w==mode for w,t in s['turns']) for mode in MODES[:2])]
    cohort(all_dev,35,12); cohort(dev,33,12)
    require(ids(all_dev)-ids(dev)=={451,458} and not ids(train)&ids(all_dev), 'Unexpected Dev cohort')
    for s in dev:
        k=str(s['id'])
        require(d['data_hashes'][k]==s['file_hash'] and d['dev_labels'][k]==[s['label'],s['score']], f'Dev changed: {k}')
    return dev


def frozen(c):
    base=HERE/'test_frozen_v1'
    require(sha(base/'config.json')==FROZEN_CONFIG_SHA, 'Frozen Test config hash differs from original log')
    require(sha(base/'lr_predictions.json')==FROZEN_LR_SHA, 'Frozen LR prediction hash differs from original log')
    lock=read(base/'prediction_lock.json')
    require(set(lock)=={'config.json','segments.json','input_lengths.json','lr_predictions.json','qwen_predictions.jsonl'}, 'Unexpected frozen lock fields')
    for name,h in lock.items():
        require(sha(base/name)==h, f'Frozen hash mismatch: {name}')
    cfg=read(base/'config.json')
    require(cfg['excluded_missing_speaker']==[480] and len(cfg['test_ids'])==47 and len(cfg['common_ids'])==46, 'Unexpected Test cohort')
    require(set(cfg['test_ids'])-set(cfg['common_ids'])=={480}, 'Unexpected exclusion')
    require(cfg['control_sha256']==sha(c.__file__) and cfg['source_sha256']==sha(c.SOURCE), 'Original source changed')
    return base,cfg


def load_test(c,m,cfg,train,d):
    require(cfg['train_ids']==[s['id'] for s in train], 'Train order/cohort mismatch')
    require(cfg['dev_config_sha256']==sha(HERE/'dev_control_v1/config.json'), 'Dev config mismatch')
    require(cfg['train_label_file_sha256']==sha(c.ROOT/'DAIC-WOZ/train_split_Depression_AVEC2017.csv'), 'Train CSV changed')
    require(not set(cfg['test_ids']) & (ids(train)|{int(x) for x in d['dev_labels']}|{451,458}), 'Split overlap')
    test=[]
    # Only frozen common IDs; never reads Test outcome labels in prediction stage.
    for pid in cfg['common_ids']:
        p=c.ROOT/'DAIC-WOZ'/f'{pid}_P/{pid}_TRANSCRIPT.csv'
        h=sha(p)
        require(h==cfg['test_transcript_sha256'][str(pid)], f'Test transcript changed: {pid}')
        turns=[(r['speaker'].strip().lower(),r['value'].strip()) for r in m.read_table(p)
               if r['speaker'].strip().lower() in MODES[:2] and r['value'].strip()]
        require(all(any(w==mode for w,t in turns) for mode in MODES[:2]), f'Missing speaker: {pid}')
        test.append(dict(id=pid,turns=turns,file_hash=h))
    cohort(test,46)
    return test


def predict(c,train,target):
    rows=[]
    for mode in MODES:
        # Exactly M1 rendering: role prefixes only for full dialogue.
        tx=[c.render_lr(s,mode,range(len(s['turns']))) for s in train]
        x=[c.render_lr(s,mode,range(len(s['turns']))) for s in target]
        y=[s['label'] for s in train]
        for name in NAMES:
            pred,score,kind=fit_predict(name,tx,y,x)
            for s,p,v in zip(target,pred,score):
                rows.append(dict(model=name,mode=mode,id=s['id'],prediction=int(p),score=float(v),score_type=kind))
            print(f'{name:16s} {mode:12s} predicted {len(target)}',flush=True)
    return rows


def verify_lr(rows, ref_path, target_ids):
    ref=[r for r in read(ref_path) if r['condition']=='M1_original_full']
    by={(r['mode'],r['id']):r for r in ref}
    require(len(by)==len(ref)==len(MODES)*len(target_ids), 'Bad original LR reference')
    require(set(by)=={(v,i) for v in MODES for i in target_ids}, 'LR cohort mismatch')
    for r in rows:
        if r['model']!='LR': continue
        old=by[(r['mode'],r['id'])]
        require(r['prediction']==old['prediction'] and math.isclose(r['score'],old['probability'],rel_tol=1e-8,abs_tol=1e-9),
                f'Original LR not reproduced: {r["mode"]}/{r["id"]}; stop and inspect environment')
    print('Original M1 LR prediction and probability audit: PASS',flush=True)


def config(c,train,target,split):
    return dict(note=NOTE,split=split,train_ids=[s['id'] for s in train],target_ids=[s['id'] for s in target],
                train_hashes={str(s['id']):s['file_hash'] for s in train},
                target_hashes={str(s['id']):s['file_hash'] for s in target},
                train_labels={str(s['id']):s['label'] for s in train},
                script_sha256=sha(__file__),control_sha256=sha(c.__file__),source_sha256=sha(c.SOURCE),
                dev_config_sha256=sha(HERE/'dev_control_v1/config.json'),
                versions={n:md.version(n) for n in ('scikit-learn','numpy','scipy')},
                models=model_config(),tfidf=vectorizer().get_params(),modes=list(MODES),
                rendering='M1 full coverage; speaker prefix only in full view')


def evaluate(rows, labels):
    expected={(n,v,i) for n in NAMES for v in MODES for i in labels}
    by={(r['model'],r['mode'],r['id']):r for r in rows}
    require(len(rows)==len(by) and set(by)==expected,'Incomplete/duplicate predictions')
    report={}
    ii=sorted(labels)
    for name in NAMES:
        for mode in MODES:
            rr=[by[(name,mode,i)] for i in ii]
            require(all(r['prediction'] in (0,1) and math.isfinite(r['score']) for r in rr), 'Invalid prediction')
            report[f'{name}/{mode}']=metrics([labels[i] for i in ii],[r['prediction'] for r in rr],[r['score'] for r in rr])
    return report


def output_results(out,report,rows,labels):
    write(out/'metrics.json',dict(note=NOTE,metrics=report))
    p=out/'metrics.csv'; require(not p.exists(),f'Exists: {p}')
    with p.open('x',encoding='utf-8',newline='') as f:
        w=csv.writer(f); w.writerow(['model','view','n','accuracy','macro_f1','positive_f1','auroc','tn','fp','fn','tp'])
        for k,r in report.items():
            w.writerow([*k.split('/'),r['n'],r['accuracy'],r['macro_f1'],r['positive_f1'],r['auroc'],*sum(r['confusion_matrix'],[])])
    write(out/'subject_predictions.json',[dict(r,true_binary=labels[r['id']]) for r in rows])
    print('\nMODEL                 P MF1   E MF1   F MF1   P AUC   E AUC   F AUC   E-P MF1')
    for name in NAMES:
        a=[report[f'{name}/{v}']['macro_f1'] for v in MODES]
        b=[report[f'{name}/{v}']['auroc'] for v in MODES]
        print(f'{name:20s} '+ ' '.join(f'{z:7.4f}' for z in a+b+[a[1]-a[0]]))
    print('Saved:',out,flush=True)


def audit_labels(base,cfg,raw_path=None):
    # Reuse the exact outcomes already evaluated in the frozen project. Optionally verify raw CSV by original SHA.
    old=read(base/'test_metrics.json')
    require(old['label_sha256']==FROZEN_LABEL_SHA and old['prediction_lock']==read(base/'prediction_lock.json'), 'Original report provenance mismatch')
    if raw_path is not None:
        require(sha(raw_path)==FROZEN_LABEL_SHA,'Raw label SHA differs from original Test evaluation')
    joined=read(base/'test_subject_predictions.json')
    truths={}
    for r in joined:
        i=int(r['id']); pair=(int(r['true_binary']),int(r['true_score']))
        require(pair[0] in (0,1) and 0<=pair[1]<=24 and pair[0]==int(pair[1]>=10),'Inconsistent frozen truth')
        require(i not in truths or truths[i]==pair,'Inconsistent repeated label')
        truths[i]=pair
    require(set(truths)==set(cfg['common_ids']) and Counter(y for y,s in truths.values())=={0:32,1:14}, 'Unexpected Test labels')
    labels={i:y for i,(y,s) in truths.items()}
    if raw_path is not None:
        raw={}
        with Path(raw_path).open(encoding='utf-8-sig',newline='') as f:
            sample=f.read(4096); f.seek(0)
            for row in csv.DictReader(f,dialect=csv.Sniffer().sniff(sample,delimiters=',\t')):
                z={''.join(ch for ch in k.lower() if ch.isalnum()):v for k,v in row.items()}
                i=int(float(z['participantid'])); y=int(float(z.get('phq8binary',z.get('phqbinary')))); s=int(float(z.get('phq8score',z.get('phqscore'))))
                require(i not in raw,'Duplicate raw label'); raw[i]=(y,s)
        require(set(raw)==set(cfg['test_ids']) and all(raw[i]==truths[i] for i in truths),'Raw labels disagree with frozen joined output')
    # Audit original LR metrics against locked raw LR predictions, not just joined prediction fields.
    orig=read(base/'lr_predictions.json')
    for mode in MODES:
        rr=[r for r in orig if r['condition']=='M1_original_full' and r['mode']==mode]
        require(len(rr)==46 and {r['id'] for r in rr}==set(labels),'Invalid frozen LR rows')
        got=metrics([labels[r['id']] for r in rr],[r['prediction'] for r in rr],[r['probability'] for r in rr])
        want=old['metrics'][f'M1_original_full/{mode}']
        require(got['confusion_matrix']==want['confusion_matrix'] and all(math.isclose(got[k],want[k],abs_tol=1e-12) for k in ('macro_f1','positive_f1','accuracy','auroc')), 'Frozen labels/metrics disagree')
    return labels


def self_test():
    docs=['good happy calm day','good calm happy morning','good happy calm life','sad tired sleep bad','sad sleep tired night','sad tired bad day']
    yy=[0,0,0,1,1,1]
    rows=[]
    for mode in MODES:
        for name in NAMES:
            p,s,k=fit_predict(name,docs,yy,docs)
            for i,(a,b) in enumerate(zip(p,s)):
                rows.append(dict(model=name,mode=mode,id=i,prediction=a,score=b,score_type=k))
    r=evaluate(rows,dict(enumerate(yy)))
    require(len(r)==12 and all(x['n']==6 for x in r.values()),'Synthetic evaluation failed')
    print('SELF-TEST OK: 4 classifiers, 3 views, continuous AUROC, complete prediction grid. No real data read.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=['self-test','dev','predict-test','evaluate-test'])
    p.add_argument('--labels',type=Path,help='Optional original Test label CSV; evaluate-test only, exact original SHA required')
    a=p.parse_args()
    require(a.labels is None or a.stage=='evaluate-test','Labels allowed only in evaluate-test')
    if a.stage=='self-test': return self_test()
    import cscwd_control_v1 as c
    require(Path(c.__file__).resolve()==HERE/'cscwd_control_v1.py','Run next to original control script')
    outroot=HERE/'traditional_extension_v1'
    out=outroot/('dev' if a.stage=='dev' else 'test')
    if a.stage=='evaluate-test':
        base,cfg=frozen(c)
        lock=read(out/'prediction_lock.json')
        require(lock=={n:sha(out/n) for n in ('config.json','predictions.json')},'Extension prediction lock mismatch')
        ec=read(out/'config.json')
        require(ec['script_sha256']==sha(__file__) and ec['frozen_config_sha256']==sha(base/'config.json'),'Extension config changed')
        require(not (out/'metrics.json').exists() and not (out/'metrics.csv').exists() and not (out/'subject_predictions.json').exists(),'Already evaluated; refusing overwrite')
        rows=read(out/'predictions.json'); labels=audit_labels(base,cfg,a.labels)
        require(set(ec['target_ids'])==set(labels),'Target IDs mismatch')
        verify_lr(rows,base/'lr_predictions.json',set(labels))
        return output_results(out,evaluate(rows,labels),rows,labels)
    require(not out.exists(),f'Output exists: {out}; no overwrite')
    m,d,train=load_train_dev(c)
    if a.stage=='dev':
        target=load_dev(m,d,train)
        ref=HERE/'dev_control_v1/lr_subject_predictions.json'
    else:
        base,cfg=frozen(c); target=load_test(c,m,cfg,train,d); ref=base/'lr_predictions.json'
    conf=config(c,train,target,'dev' if a.stage=='dev' else 'test')
    # TfidfVectorizer defaults include Python type objects, so serialize their readable names.
    conf['tfidf']={k:(str(v) if isinstance(v,type) else v) for k,v in conf['tfidf'].items()}
    if a.stage=='predict-test': conf['frozen_config_sha256']=sha(base/'config.json')
    rows=predict(c,train,target)
    verify_lr(rows,ref,ids(target))
    out.mkdir(parents=True,exist_ok=False)
    write(out/'config.json',conf); write(out/'predictions.json',rows)
    write(out/'prediction_lock.json',{n:sha(out/n) for n in ('config.json','predictions.json')})
    if a.stage=='dev':
        labels={s['id']:s['label'] for s in target}
        output_results(out,evaluate(rows,labels),rows,labels)
    else:
        print('Test predictions locked. No Test labels read and no Test metrics computed.',flush=True)
        print('Saved:',out,flush=True)


if __name__=='__main__': main()
