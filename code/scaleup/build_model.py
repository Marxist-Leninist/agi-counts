"""Stage B: build the pruned scaled Counts model from stage A pair tables.

For each order d, group (context, byte) pairs by context, drop contexts
whose total count is below the per-order threshold (pruning is reported),
and store tables[d] = {context_bytes: (total, ((byte, count), ...))}.
Serialised with pickle to model_scaled.pkl.

Prediction semantics are IDENTICAL to the original AGI Counts page /
~/workspace/agi-counts-eval/score.py (start from uniform; for d ascending,
scale by a/(tot+a) and add count/(tot+a), a = alpha[d] + beta * n_distinct),
extended to orders 9-10 with alpha = 0.125 (same value as orders 2-8).
"""
import json, os, pickle, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAXD = 10

# per-order minimum context total to keep (set after stage A stats)
THRESH = {0: 1, 1: 1, 2: 1, 3: 1, 4: 1, 5: 2, 6: 2, 7: 3, 8: 3, 9: 4, 10: 5}

def build(thresh):
    tables = []
    info = {}
    for d in range(0, MAXD + 1):
        keys = np.load(os.path.join(ROOT, f'pairs_d{d}.npy'))
        agg = np.load(os.path.join(ROOT, f'paircounts_d{d}.npy'))
        if d == 0:
            total = int(agg.sum())
            entries = tuple((int(keys[j, 0]), int(agg[j]))
                            for j in range(len(keys)))
            tables.append({b'': (total, entries)})
            info[d] = {'contexts_kept': 1, 'contexts_total': 1,
                       'threshold': thresh[d]}
            print(f'order 0: 1 context, total {total}')
            continue
        ctx_bytes = keys[:, :d]
        # contexts are contiguous runs because keys are sorted
        change = np.any(ctx_bytes[1:] != ctx_bytes[:-1], axis=1)
        starts = np.concatenate(([0], np.nonzero(change)[0] + 1))
        ends = np.concatenate((starts[1:], [len(keys)]))
        totals = np.add.reduceat(agg, starts)
        keep = totals >= thresh[d]
        tab = {}
        for si, ei, tot, kp in zip(starts, ends, totals, keep):
            if not kp:
                continue
            ctx = bytes(ctx_bytes[si])
            entries = tuple((int(keys[j, d]), int(agg[j]))
                            for j in range(si, ei))
            tab[ctx] = (int(tot), entries)
        tables.append(tab)
        info[d] = {'contexts_kept': int(keep.sum()),
                   'contexts_total': int(len(starts)),
                   'threshold': thresh[d]}
        print(f'order {d}: kept {int(keep.sum())} / {len(starts)} contexts '
              f'(threshold {thresh[d]})')
    return tables, info

def main():
    if os.path.exists(os.path.join(HERE, 'thresh_override.json')):
        ov = json.load(open(os.path.join(HERE, 'thresh_override.json')))
        THRESH.update({int(k): v for k, v in ov.items()})
    tables, info = build(THRESH)
    out = os.path.join(ROOT, 'model_scaled.pkl')
    with open(out, 'wb') as f:
        pickle.dump({'tables': tables, 'info': info, 'max_order': MAXD},
                    f, protocol=4)
    size = os.path.getsize(out)
    total_ctx = sum(v['contexts_kept'] for v in info.values())
    print(f'model: {total_ctx} contexts kept, pickle {size} bytes -> {out}')
    json.dump({'info': {str(k): v for k, v in info.items()},
               'total_contexts': total_ctx, 'pickle_bytes': size,
               'thresholds': THRESH},
              open(os.path.join(ROOT, 'model_info.json'), 'w'), indent=1)

if __name__ == '__main__':
    main()
