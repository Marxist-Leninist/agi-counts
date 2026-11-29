"""Scaled AGI Counts model — NPZ checkpoint loader.

Drop-in replacement for the original pickle-based scaled_model.py: same
prediction semantics (original AGI Counts page predict(), extended to
orders 0..10; alpha = [256, 256, 0.125 x 9], beta = 4), but the checkpoint
is the non-pickle counts-scaled.npz produced by tools/export_scaled_npz.py.

Usage:
    import scaled_model_npz
    p = scaled_model_npz.predict(b'preceding bytes')
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ_PATH = os.path.join(HERE, '..', 'checkpoints', 'counts-scaled.npz')
ALPHA = [256.0, 256.0] + [0.125] * 9
BETA = 4.0
MAXD = 10

_cache = None


def load():
    global _cache
    if _cache is not None:
        return _cache
    z = np.load(NPZ_PATH)
    tables = []
    for d in range(MAXD + 1):
        ctx = z[f'ctx_{d}']
        tot = z[f'tot_{d}']
        off = z[f'ent_off_{d}']
        eb = z[f'ent_byte_{d}']
        ec = z[f'ent_cnt_{d}']
        tab = {}
        for j in range(len(tot)):
            entries = tuple((int(eb[k]), int(ec[k]))
                            for k in range(int(off[j]), int(off[j + 1])))
            tab[bytes(ctx[j])] = (int(tot[j]), entries)
        tables.append(tab)
    _cache = tables
    return tables


def predict(tail):
    """tail: preceding bytes (any length; last MAXD used). Returns list of
    256 probabilities, exactly mirroring the original predict()."""
    tables = load()
    p = [1.0 / 256.0] * 256
    L = len(tail)
    for d in range(0, min(MAXD, L) + 1):
        z = tables[d].get(tail[L - d:] if d else b'')
        if z is None:
            continue
        tot, entries = z
        a = ALPHA[d] + BETA * len(entries)
        den = tot + a
        f = a / den
        p = [x * f for x in p]
        for (b, c) in entries:
            p[b] += c / den
    return p
