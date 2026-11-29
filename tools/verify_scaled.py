"""Memory-lean verification of counts-scaled.npz: score the frozen held-out
set with the exact scaled-model predict() semantics, but look contexts up
by binary search over the sorted NPZ context rows instead of building
4.24M-entry dicts (the box is shared; dict building was OOM-killed).

Contexts of order d are stored sorted lexicographically; encoding each
fixed-length context as integer(s) preserves that order, so np.searchsorted
finds the row. Semantics identical to code/scaled_model_npz.py.
"""
import glob, json, math, os, sys
import numpy as np

REL = os.path.expanduser('~/workspace/agi-counts-release')
PASS_DIR = os.path.expanduser('~/workspace/905b-heldout-eval/dataset/v1/passages')
ALPHA = [256.0, 256.0] + [0.125] * 9
BETA = 4.0
MAXD = 10

z = np.load(os.path.join(REL, 'checkpoints', 'counts-scaled.npz'))


def encode(ctx_arr):
    """Encode each row (fixed length d<=10) as (hi uint64, lo uint16)."""
    n, d = ctx_arr.shape
    hi = np.zeros(n, dtype=np.uint64)
    for j in range(min(d, 8)):
        hi = (hi << 8) | ctx_arr[:, j].astype(np.uint64)
    lo = np.zeros(n, dtype=np.uint64)
    for j in range(8, d):
        lo = (lo << 8) | ctx_arr[:, j].astype(np.uint64)
    return hi, lo


ORDERS = []
for d in range(MAXD + 1):
    ctx = z[f'ctx_{d}']
    hi, lo = encode(ctx)
    ORDERS.append({'d': d, 'hi': hi, 'lo': lo, 'tot': z[f'tot_{d}'],
                   'off': z[f'ent_off_{d}'], 'eb': z[f'ent_byte_{d}'],
                   'ec': z[f'ent_cnt_{d}']})


def lookup(o, tail_d):
    d = o['d']
    if d == 0:
        row = 0
    else:
        hi = np.uint64(0)
        for j in range(min(d, 8)):
            hi = (np.uint64(hi) << np.uint64(8)) | np.uint64(tail_d[j])
        lo = np.uint64(0)
        for j in range(8, d):
            lo = (np.uint64(lo) << np.uint64(8)) | np.uint64(tail_d[j])
        idx = np.searchsorted(o['hi'], hi)
        row = -1
        while idx < len(o['hi']) and o['hi'][idx] == hi:
            if o['lo'][idx] == lo:
                row = int(idx)
                break
            idx += 1
        if row < 0:
            return None
    s, e = int(o['off'][row]), int(o['off'][row + 1])
    return int(o['tot'][row]), o['eb'][s:e], o['ec'][s:e]


def predict(tail):
    p = [1.0 / 256.0] * 256
    L = len(tail)
    for d in range(0, min(MAXD, L) + 1):
        z_ = lookup(ORDERS[d], tail[L - d:] if d else b'')
        if z_ is None:
            continue
        tot, ebs, ecs = z_
        a = ALPHA[d] + BETA * len(ebs)
        den = tot + a
        f = a / den
        p = [x * f for x in p]
        for b, c in zip(ebs.tolist(), ecs.tolist()):
            p[b] += c / den
    return p


ref = json.load(open(os.path.expanduser(
    '~/workspace/agi-counts-scaleup/score_base.json')))
tot_bits = tot_bytes = 0.0
per = {}
max_dev = 0.0
for f in sorted(glob.glob(os.path.join(PASS_DIR, '*.txt'))):
    data = open(f, 'rb').read()
    bits = 0.0
    for i, byte in enumerate(data):
        p = predict(data[max(0, i - 10):i])
        bits += -math.log2(p[byte])
    name = os.path.basename(f)
    bpb = bits / len(data)
    per[name] = bpb
    max_dev = max(max_dev, abs(bpb - ref['per_passage'][name]['bpb']))
    tot_bits += bits; tot_bytes += len(data)
    print(f'[scaled] {name}: {bpb:.6f} (ref {ref["per_passage"][name]["bpb"]:.6f})',
          flush=True)
bpb = tot_bits / tot_bytes
print(f'[scaled] TOTAL BPB {bpb:.6f} vs target {ref["bpb"]:.6f} '
      f'max per-passage dev {max_dev:.2e}')
out = {'scaled': {'bpb': bpb, 'target': ref['bpb'],
                  'abs_dev': abs(bpb - ref['bpb']),
                  'max_per_passage_dev': max_dev, 'per_passage': per}}
json.dump(out, open('/tmp/verify_scaled.json', 'w'), indent=1)
