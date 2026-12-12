#!/usr/bin/env python3
"""Fixed uniform-prior replacement using completed paired prediction records."""
import argparse
import json
import math
from pathlib import Path
from learned_pointer import NATIVE_VOCAB, metrics, read_jsonl, save_json, write_predictions
from evaluate_existing import aggregate_modes, paired_changes

p=argparse.ArgumentParser()
p.add_argument('--aggregate',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
if a.output.exists(): raise FileExistsError('Control output already exists')
completion=json.loads((a.aggregate/'completion.json').read_text())
assert completion['gate_passed'] and completion['test_unsealed']
a.output.mkdir()
results=[]
paired=[]
for seed in (11,22,33):
    base=a.aggregate/f'seed{seed}'
    pointer=read_jsonl(base/'hybrid_memory_off'/'test-predictions.jsonl')
    hybrid=read_jsonl(base/'hybrid'/'test-predictions.jsonl')
    assert [r['id'] for r in pointer]==[r['id'] for r in hybrid]
    rows=[]
    for left,right in zip(pointer,hybrid):
        assert left['target']==right['target']
        g=right['counts_weight']
        assert 0<=g<=1 and left['gold_nll_bits'] is not None
        x=math.log1p(-g)-left['gold_nll_bits']*math.log(2) if g<1 else -math.inf
        y=math.log(g)-math.log(NATIVE_VOCAB) if g>0 else -math.inf
        m=max(x,y)
        logp=m+math.log(math.exp(x-m)+math.exp(y-m))
        token=left['predicted_token'] if g<1 else 0
        rows.append(dict(left, mode='hybrid_uniform_prior',predicted_token=token,
                         correct=token==left['target'],gold_nll_bits=-logp/math.log(2),counts_weight=g))
    result=metrics(rows)
    result.update(mode='hybrid_uniform_prior',seed=seed,
                  mean_counts_weight=sum(r['counts_weight'] for r in rows)/len(rows),
                  scope='Same trained hybrid pointer and gate; native table replaced by uniform prior without fitting')
    save_json(a.output/f'seed{seed}.json',result)
    write_predictions(a.output/f'seed{seed}-predictions.jsonl',rows)
    results.append(result)
    paired.append(dict(seed=seed,before='hybrid_uniform_prior',after='hybrid',**paired_changes(rows,hybrid)))
primary=json.loads((a.aggregate/'seed-results.json').read_text())
save_json(a.output/'ranking-with-diagnostic.json',aggregate_modes(primary+results))
save_json(a.output/'paired-uniform-versus-counts.json',paired)
save_json(a.output/'completion.json',{'fitting_performed':False,'trained_weights_changed':False,'primary_selection_changed':False})
print(json.dumps(aggregate_modes(primary+results),indent=2))
