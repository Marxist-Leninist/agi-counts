"""Export the Round 4 scaled Counts model from its source pair tables
(pairs_d*.npy / paircounts_d*.npy in ~/workspace/agi-counts-scaleup/) into a
single non-pickle NPZ checkpoint.

Rebuild logic mirrors agi-counts-scaleup/code/build_model.py exactly,
including the thresh_override.json thresholds that produced model_info.json
(final thresholds {0:1,1:1,2:1,3:1,4:1,5:2,6:3,7:5,8:5,9:10,10:10}).

NPZ layout, per order d (0..10):
  ctx_{d}     uint8 (n_ctx, d)   context bytes, one row per kept context
  tot_{d}     int64 (n_ctx,)     total count of the context
  ent_off_{d} int64 (n_ctx+1,)   offsets into the entry arrays
  ent_byte_{d} uint8 (n_ent,)    continuation byte per entry
  ent_cnt_{d} int64 (n_ent,)     count per entry
Plus 'meta': JSON string with thresholds / alpha / beta / max_order.
"""
import json, os, sys
import numpy as np

SRC = os.path.expanduser('~/workspace/agi-counts-scaleup')
OUT = os.path.expanduser('~/workspace/agi-counts-release/checkpoints/counts-scaled.npz')
MAXD = 10
THRESH = {0: 1, 1: 1, 2: 1, 3: 1, 4: 1, 5: 2, 6: 2, 7: 3, 8: 3, 9: 4, 10: 5}
ov = json.load(open(os.path.join(SRC, 'code', 'thresh_override.json')))
THRESH.update({int(k): v for k, v in ov.items()})

arrays = {}
info = {}
for d in range(0, MAXD + 1):
    keys = np.load(os.path.join(SRC, f'pairs_d{d}.npy'))
    agg = np.load(os.path.join(SRC, f'paircounts_d{d}.npy'))
    if d == 0:
        arrays['ctx_0'] = np.zeros((1, 0), dtype=np.uint8)
        arrays['tot_0'] = np.array([int(agg.sum())], dtype=np.int64)
        arrays['ent_off_0'] = np.array([0, len(keys)], dtype=np.int64)
        arrays['ent_byte_0'] = keys[:, 0].astype(np.uint8)
        arrays['ent_cnt_0'] = agg.astype(np.int64)
        info[0] = {'contexts_kept': 1, 'contexts_total': 1, 'threshold': THRESH[0]}
        print('order 0: 1 context')
        continue
    ctx_bytes = keys[:, :d]
    change = np.any(ctx_bytes[1:] != ctx_bytes[:-1], axis=1)
    starts = np.concatenate(([0], np.nonzero(change)[0] + 1))
    ends = np.concatenate((starts[1:], [len(keys)]))
    totals = np.add.reduceat(agg, starts)
    keep = totals >= THRESH[d]
    kept_starts = starts[keep]
    kept_ends = ends[keep]
    n_ctx = int(keep.sum())
    ctx_arr = ctx_bytes[kept_starts] if n_ctx else np.zeros((0, d), dtype=np.uint8)
    tot_arr = totals[keep].astype(np.int64)
    ent_off = np.zeros(n_ctx + 1, dtype=np.int64)
    ent_byte_parts, ent_cnt_parts = [], []
    for j, (si, ei) in enumerate(zip(kept_starts, kept_ends)):
        ent_byte_parts.append(keys[si:ei, d].astype(np.uint8))
        ent_cnt_parts.append(agg[si:ei].astype(np.int64))
        ent_off[j + 1] = ent_off[j] + (ei - si)
    arrays[f'ctx_{d}'] = ctx_arr
    arrays[f'tot_{d}'] = tot_arr
    arrays[f'ent_off_{d}'] = ent_off
    arrays[f'ent_byte_{d}'] = (np.concatenate(ent_byte_parts) if ent_byte_parts
                               else np.zeros(0, dtype=np.uint8))
    arrays[f'ent_cnt_{d}'] = (np.concatenate(ent_cnt_parts) if ent_cnt_parts
                              else np.zeros(0, dtype=np.int64))
    info[d] = {'contexts_kept': n_ctx, 'contexts_total': int(len(starts)),
               'threshold': THRESH[d]}
    print(f'order {d}: kept {n_ctx} / {len(starts)} contexts (threshold {THRESH[d]})')

arrays['meta'] = np.array([json.dumps({
    'format': 'counts-npz-v1', 'max_order': MAXD, 'thresholds': THRESH,
    'alpha': [256.0, 256.0] + [0.125] * 9, 'beta': 4.0,
    'info': {str(k): v for k, v in info.items()},
    'total_contexts': sum(v['contexts_kept'] for v in info.values()),
})])
np.savez_compressed(OUT, **arrays)
print('total contexts:', sum(v['contexts_kept'] for v in info.values()))
print('wrote', OUT, os.path.getsize(OUT), 'bytes')

# cross-check against the recorded model_info.json
ref = json.load(open(os.path.join(SRC, 'model_info.json')))
ok = all(info[d]['contexts_kept'] == ref['info'][str(d)]['contexts_kept']
         for d in range(MAXD + 1))
print('context counts match model_info.json:', ok)
sys.exit(0 if ok else 1)
