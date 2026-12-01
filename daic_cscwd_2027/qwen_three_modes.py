#!/usr/bin/env python3
"""DAIC-WOZ Dev-only exploratory Qwen3.5-9B 3-view comparison.
Read-only on original data/models. Outputs predictions outside original run folders.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ['TOKENIZERS_PARALLELISM'] = 'false'

ROOT = Path('/root/autodl-tmp')
MODEL = ROOT / 'QWEN/Qwen3.5-9B'
DATA = ROOT / 'DAIC-WOZ-DEV'
LABELS = ROOT / 'DAIC-WOZ/dev_split_Depression_AVEC2017.csv'
OUT = ROOT / 'daic_cogsci_probes/qwen_three_modes_v1'
MODES = ('participant', 'ellie', 'full')
MAX_INPUT_TOKENS = 1536

PROMPT = """You are a research assistant estimating the PHQ-8 total score from a clinical interview excerpt.
PHQ-8 concerns eight symptoms over the past two weeks: diminished interest, low mood, sleep change, fatigue, appetite change, negative self-evaluation, concentration problems, and psychomotor change.
The provided excerpt may contain participant statements, interviewer questions, or both. Only use available text. An interviewer question is not proof that a participant has endorsed a symptom; do not invent missing answers. Past therapy or diagnosis alone does not establish present symptoms. Unmentioned symptoms are not necessarily absent.
Estimate the PHQ-8 score from 0 to 24, not a clinical diagnosis. Do not use participant identifiers or memorized labels.
Return ONLY JSON with one integer field: {"phq8_score": 0}. Replace 0 with your estimate. No commentary."""


def read_table(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        first = f.readline()
        f.seek(0)
        return list(csv.DictReader(f, delimiter='\t' if '\t' in first else ','))


def read_dev():
    subjects = []
    for r in read_table(LABELS):
        pid = int(float(r['Participant_ID']))
        score = int(float(r['PHQ8_Score']))
        label = int(float(r['PHQ8_Binary']))
        assert 0 <= score <= 24 and label == int(score >= 10), (pid, score, label)
        path = DATA / f'{pid}_P/{pid}_TRANSCRIPT.csv'
        turns = []
        for x in read_table(path):
            who = (x['speaker'] or '').strip().lower()
            value = (x['value'] or '').strip()
            if value and who in ('ellie', 'participant'):
                turns.append((who, value))
        subjects.append(dict(id=pid, score=score, label=label, turns=turns,
                             file_hash=hashlib.sha256(path.read_bytes()).hexdigest()))
    assert len(subjects) == 35 and len({x['id'] for x in subjects}) == 35
    return sorted(subjects, key=lambda r: r['id'])


def pick_indices(n, k):
    if k >= n:
        return list(range(n))
    a, b = k // 3, k // 3
    c = k - a - b
    m = max(a, (n - b) // 2)
    m = min(m, n - b - c)
    return sorted(set(range(a)) | set(range(m, m + b)) | set(range(n-c, n)))


def render(turns, ids, mode):
    chosen = []
    for i in ids:
        who, value = turns[i]
        if mode == 'full' or mode == who:
            chosen.append(f'{who.title()}: {value}')
    return ('Selected chronologically ordered interview turns follow. '
            'Some turns may have been omitted to fit the input budget.\n' +
            '\n'.join(chosen))


def tokenize(processor, content):
    return processor.apply_chat_template(
        [{'role': 'system', 'content': PROMPT},
         {'role': 'user', 'content': content}],
        tokenize=True, add_generation_prompt=True, enable_thinking=False,
        return_dict=True, return_tensors='pt')


def prepare_inputs(processor, turns):
    n = len(turns)
    assert n >= 3

    def attempt(k):
        ids = pick_indices(n, k)
        inputs = {m: tokenize(processor, render(turns, ids, m)) for m in MODES}
        fits = all(v['input_ids'].shape[-1] <= MAX_INPUT_TOKENS for v in inputs.values())
        return fits, ids, inputs

    fits, ids, inputs = attempt(n)
    if fits:
        return ids, inputs

    lo, hi, best = 3, n - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2
        good, mid_ids, mid_inputs = attempt(mid)
        if good:
            best = mid_ids, mid_inputs
            lo = mid + 1
        else:
            hi = mid - 1
    if best is None:
        raise RuntimeError('No common segment fits token budget; inspect long utterances')
    return best


def extract_score(text):
    obj = json.loads(text.strip())
    if not isinstance(obj, dict) or set(obj) != {'phq8_score'}:
        raise ValueError(f'Unexpected output format: {text[:200]!r}')
    value = obj['phq8_score']
    if type(value) is not int or not 0 <= value <= 24:
        raise ValueError(f'Invalid score: {text[:200]!r}')
    return value


def summarize(rows):
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, mean_absolute_error
    a = [r['label'] for r in rows]
    p = [int(r['pred_score'] >= 10) for r in rows]
    return dict(n=len(rows), macro_f1=round(f1_score(a, p, labels=[0, 1], average='macro', zero_division=0), 5),
                positive_f1=round(f1_score(a, p, pos_label=1, zero_division=0), 5),
                accuracy=round(accuracy_score(a, p), 5),
                mae=round(mean_absolute_error([r['score'] for r in rows], [r['pred_score'] for r in rows]), 5),
                confusion_matrix=confusion_matrix(a, p, labels=[0, 1]).tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0, help='0=all common Dev subjects; 2=smoke test')
    args = ap.parse_args()
    subjects = read_dev()
    missing = [r['id'] for r in subjects if not any(who == 'ellie' for who, _ in r['turns'])]
    common = [r for r in subjects if r['id'] not in missing]
    print('Dev total:', len(subjects), 'missing Ellie:', missing, 'common:', len(common), flush=True)
    if args.limit > 0:
        common = common[:args.limit]
    assert common

    OUT.mkdir(parents=True, exist_ok=True)
    fp = OUT / 'predictions.jsonl'
    run_hash = hashlib.sha256((str(MODEL) + PROMPT + str(MAX_INPUT_TOKENS) + 'common_segment_v1').encode()).hexdigest()
    cache = {}
    if fp.exists():
        for line in fp.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r = json.loads(line)
                if r['run_hash'] != run_hash:
                    raise RuntimeError('Cache settings changed, use a fresh OUT folder')
                cache[(r['id'], r['mode'])] = r

    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    print('Loading base Qwen3.5-9B (no QLoRA)...', flush=True)
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map={'': 0}, local_files_only=True)
    model.eval()

    for i, s in enumerate(common, 1):
        if all((s['id'], m) in cache for m in MODES):
            if all(cache[(s['id'], m)]['file_hash'] == s['file_hash'] for m in MODES):
                print(f'[{i}/{len(common)}] ID={s["id"]} cached', flush=True)
                continue
            raise RuntimeError(f'Input changed for cached ID={s["id"]}')
        ids, inputs = prepare_inputs(processor, s['turns'])
        for mode in MODES:
            key = (s['id'], mode)
            if key in cache:
                if cache[key]['file_hash'] != s['file_hash']:
                    raise RuntimeError(f'Input changed for cached {key}')
                continue
            x = inputs[mode]
            count = int(x['input_ids'].shape[-1])
            with torch.inference_mode():
                result = model.generate(**x.to(model.device), do_sample=False, max_new_tokens=96)
            raw = processor.decode(result[0][count:], skip_special_tokens=True)
            try:
                score = extract_score(raw)
            except Exception as exc:
                raise RuntimeError(f'ID={s["id"]} mode={mode}: {exc}') from exc
            item = dict(id=s['id'], mode=mode, score=s['score'], label=s['label'],
                        pred_score=score, pred_binary=int(score >= 10),
                        input_tokens=count, selected_turns=len(ids), total_turns=len(s['turns']),
                        file_hash=s['file_hash'], run_hash=run_hash)
            with fp.open('a', encoding='utf-8') as f:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
                f.flush()
            cache[key] = item
            print(f'[{i}/{len(common)}] ID={s["id"]} {mode}: pred={score} true={s["score"]} tokens={count}', flush=True)

    if args.limit:
        print('Smoke test complete. Re-run without --limit to evaluate all common Dev subjects.')
        return
    summaries = {}
    for mode in MODES:
        rows = [cache[(s['id'], mode)] for s in common]
        summaries[mode] = summarize(rows)
    outpath = OUT / 'metrics_common_dev.json'
    outpath.write_text(json.dumps(dict(missing_ellie_ids=missing, prompt=PROMPT,
                                       token_budget=MAX_INPUT_TOKENS, results=summaries),
                                  ensure_ascii=False, indent=2), encoding='utf-8')
    print('\n=== SAME MODEL + SAME PROMPT + COMMON SEGMENTS / Dev ===', flush=True)
    print(json.dumps(summaries, ensure_ascii=False, indent=2), flush=True)
    print('Saved:', outpath, flush=True)


if __name__ == '__main__':
    main()
