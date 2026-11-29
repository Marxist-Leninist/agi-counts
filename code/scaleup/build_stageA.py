"""Stage A: count (context, next-byte) pairs for orders 0..MAXD from
corpus.bin using numpy sorting (no giant Python dicts).

Method: take all (MAXD+1)-byte windows, unique them with counts -> the
order-MAXD pair table. Each lower order d is then an exact aggregation of
that table (group by the last d context bytes + target byte, sum counts).
Saves per-order tables as .npy: keys (M, d+1) uint8 sorted, counts int64.
Also prints context-count statistics per order for pruning decisions.
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAXD = 10

def main():
    data = np.frombuffer(open(os.path.join(ROOT, 'corpus.bin'), 'rb').read(),
                         dtype=np.uint8)
    N = len(data)
    print(f'corpus bytes: {N}')
    win = np.lib.stride_tricks.sliding_window_view(data, MAXD + 1)
    win = np.ascontiguousarray(win)          # (N-MAXD, MAXD+1)
    print('windows:', win.shape)
    void = win.view(f'V{MAXD + 1}').ravel()
    del win
    uniq, cnts = np.unique(void, return_counts=True)
    del void
    pairs = uniq.view(np.uint8).reshape(-1, MAXD + 1)
    print(f'order-{MAXD} distinct (ctx,byte) pairs: {len(pairs)}')
    np.save(os.path.join(ROOT, f'pairs_d{MAXD}.npy'), pairs)
    np.save(os.path.join(ROOT, f'paircounts_d{MAXD}.npy'), cnts.astype(np.int64))

    stats = {}
    for d in range(0, MAXD + 1):
        sub = np.ascontiguousarray(pairs[:, MAXD - d:]) if d < MAXD else pairs
        v = sub.view(f'V{d + 1}').ravel()
        u, inv = np.unique(v, return_inverse=True)
        agg = np.bincount(inv, weights=cnts).astype(np.int64)
        keys = u.view(np.uint8).reshape(-1, d + 1)
        np.save(os.path.join(ROOT, f'pairs_d{d}.npy'), keys)
        np.save(os.path.join(ROOT, f'paircounts_d{d}.npy'), agg)
        # context totals: group pairs by context (keys are sorted, and the
        # target byte is the last column, so contexts form contiguous runs)
        ctx = keys[:, :d] if d > 0 else np.zeros((len(keys), 0), np.uint8)
        if d > 0:
            cv = np.ascontiguousarray(ctx).view(f'V{d}').ravel()
            cu, cinv = np.unique(cv, return_inverse=True)
            totals = np.bincount(cinv, weights=agg)
        else:
            totals = np.array([agg.sum()])
        st = {'pairs': int(len(keys)), 'contexts': int(len(totals))}
        for t in (2, 3, 5, 10, 20):
            st[f'ctx_total_ge_{t}'] = int((totals >= t).sum())
        stats[d] = st
        print(f'order {d:2d}: pairs={st["pairs"]:>10} contexts={st["contexts"]:>10} '
              f'>=2:{st["ctx_total_ge_2"]:>9} >=3:{st["ctx_total_ge_3"]:>9} '
              f'>=5:{st["ctx_total_ge_5"]:>9} >=10:{st["ctx_total_ge_10"]:>9}')
        del sub, v, u, inv, agg, keys
    json.dump(stats, open(os.path.join(ROOT, 'stageA_stats.json'), 'w'), indent=1)
    print('stage A done')

if __name__ == '__main__':
    main()
