"""Score the scaled model on the FROZEN held-out set
(~/workspace/905b-heldout-eval/dataset/v1/passages, 15 passages),
same methodology as ~/workspace/agi-counts-eval/score.py: causal,
per-byte teacher forcing, context resets at passage start, BPB =
total bits / total bytes.

Modes:
  base  -> scaled base model alone
  v2    -> scaled base + Round 2 v2 retrieval layer (copied code,
           round2_params.json values, base_p supplied by the scaled model)
Writes score_<mode>.json with per-passage and split (authored / PD) BPB.
"""
import glob, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scaled_model

PASS_DIR = os.path.expanduser('~/workspace/905b-heldout-eval/dataset/v1/passages')
ROOT = os.path.dirname(HERE)

V2_PARAMS = dict(max_len=48, min_len=9, len_gamma=1.0, pos_rho=1.0,
                 pos_scale=500.0, lam=0.9, kappa=1.0, w_word=1.0,
                 w_fact=0.0, lam_len_boost=0.5)

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'base'
    cr = None
    if mode == 'v2':
        import counts_retrieval_copy as cr
    results = {}
    tot_bits = tot_bytes = 0.0
    split_bits = {'authored': 0.0, 'pd': 0.0}
    split_bytes = {'authored': 0, 'pd': 0}
    for f in sorted(glob.glob(os.path.join(PASS_DIR, '*.txt'))):
        data = open(f, 'rb').read()
        bits = 0.0
        for i, byte in enumerate(data):
            base_p = scaled_model.predict(data[max(0, i - 10):i])
            if mode == 'v2':
                p, _ = cr.predict_v2(data, i, V2_PARAMS, base_p=base_p)
            else:
                p = base_p
            bits += -math.log2(p[byte])
        name = os.path.basename(f)
        results[name] = {'bytes': len(data), 'bpb': bits / len(data)}
        tot_bits += bits; tot_bytes += len(data)
        sp = 'pd' if '_pd_' in name else 'authored'
        split_bits[sp] += bits; split_bytes[sp] += len(data)
        print(f'{name}: {len(data)} bytes, {bits / len(data):.4f} bpb', flush=True)
    out = {'mode': mode, 'total_bytes': int(tot_bytes),
           'bpb': tot_bits / tot_bytes,
           'authored_bpb': split_bits['authored'] / split_bytes['authored'],
           'pd_bpb': split_bits['pd'] / split_bytes['pd'],
           'per_passage': results}
    print(f"TOTAL ({mode}): BPB = {out['bpb']:.4f}  authored "
          f"{out['authored_bpb']:.4f}  pd {out['pd_bpb']:.4f}")
    json.dump(out, open(os.path.join(ROOT, f'score_{mode}.json'), 'w'), indent=1)

if __name__ == '__main__':
    main()
