"""Verify counts-original.cnt1 + release code/counts_retrieval.py reproduce
the frozen v4 score (overall BPB 2.0064) on the frozen held-out set.
The v4 configuration is assembled exactly as the reference run
(score_bpb_round5.py) did: Round 2 params + Round 3 copy params + Round 5
alias flags. Reference per-passage values: round5_results.json frozen_bpb_v4.
"""
import glob, json, os, sys

REL = os.path.expanduser('~/workspace/agi-counts-release')
PASS_DIR = os.path.expanduser('~/workspace/905b-heldout-eval/dataset/v1/passages')
sys.path.insert(0, os.path.join(REL, 'code'))
import counts_retrieval as cr

_r2 = json.load(open(os.path.expanduser(
    '~/workspace/agi-counts-retrieval/round2_params.json')))
_r3 = json.load(open(os.path.expanduser(
    '~/workspace/agi-counts-retrieval/round3_params.json')))
_r5 = json.load(open(os.path.expanduser(
    '~/workspace/agi-counts-retrieval/round5_params.json')))
params = {k: v for k, v in _r2.items() if not k.startswith('_')}
params.update({k: _r3[k] for k in ('lam_copy', 'kappa_copy', 'w_copy',
                                    'use_const', 'use_request', 'ex_fallback')})
params.update({k: _r5[k] for k in ('use_alias', 'alias_pairs', 'alias_list')})
ref = json.load(open(os.path.expanduser(
    '~/workspace/agi-counts-retrieval/round5_results.json')))['frozen_bpb_v4']

tot_bits = tot_bytes = 0.0
per = {}
max_dev = 0.0
for f in sorted(glob.glob(os.path.join(PASS_DIR, '*.txt'))):
    data = open(f, 'rb').read()
    bits, n = cr.score_bytes_v4(data, params)
    name = os.path.basename(f)
    per[name] = bits / n
    max_dev = max(max_dev, abs(per[name] - ref['per_passage'][name]['bpb']))
    tot_bits += bits; tot_bytes += n
    print(f'[original-v4] {name}: {bits / n:.6f} '
          f'(ref {ref["per_passage"][name]["bpb"]:.6f})', flush=True)
bpb = tot_bits / tot_bytes
print(f'[original-v4] TOTAL BPB {bpb:.6f} vs target {ref["overall_bpb"]:.6f} '
      f'max per-passage dev {max_dev:.2e}')
out = {'original_v4': {'bpb': bpb, 'target': ref['overall_bpb'],
                       'abs_dev': abs(bpb - ref['overall_bpb']),
                       'max_per_passage_dev': max_dev, 'per_passage': per}}
json.dump(out, open('/tmp/verify_original.json', 'w'), indent=1)
