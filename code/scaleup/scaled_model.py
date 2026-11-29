"""Scaled AGI Counts model: loader + predict with the original page's
semantics (see build_model.py), extended to orders 0..10.
alpha = [256, 256, 0.125 x 9], beta = 4 (orders 9-10 use 0.125 like 2-8).
"""
import os, pickle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ALPHA = [256.0, 256.0] + [0.125] * 9
BETA = 4.0
MAXD = 10

_cache = None

def load():
    global _cache
    if _cache is None:
        with open(os.path.join(ROOT, 'model_scaled.pkl'), 'rb') as f:
            _cache = pickle.load(f)['tables']
    return _cache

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
