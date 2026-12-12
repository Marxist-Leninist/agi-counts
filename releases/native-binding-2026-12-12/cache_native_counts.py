#!/usr/bin/env python3
"""Cache identified, frozen Counts distributions for a one-token pointer study.

The checkpoint is read-only. Input is a frozen JSONL dataset with integer native
tokens, one integer target, an id and a split. No target is passed to the router.
Only prompt-token probabilities and the true global argmax are needed to compute
an exact mixture argmax when the added expert distributes mass over the prompt.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    sys.path.insert(0, str(args.runtime.resolve()))
    sys.path.insert(0, str(args.decoder.resolve()))
    from discount_plus import Plus, NAME
    import runtime6200 as native

    if args.output.exists() or args.receipt.exists():
        raise ValueError("Output or receipt exists; do not overwrite a completed or partial run")
    rows = [json.loads(line) for line in args.dataset.read_text().splitlines() if line]
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError("Duplicate case id")
    for r in rows:
        if not isinstance(r['tokens'], list) or not r['tokens'] or len(r['tokens']) > 4096:
            raise ValueError("Invalid context")
        if not all(type(t) is int and 0 <= t < 201000 for t in r['tokens']):
            raise ValueError("Invalid native token")
        if type(r['target']) is not int or not 0 <= r['target'] < 201000:
            raise ValueError("Invalid target")
    profile = json.loads((args.decoder / 'profile.json').read_text())['chosen']
    model = Plus(args.model, args.learned, profile=profile, cache_entries=220000)
    start = time.perf_counter()
    completed = 0
    try:
        if model.m.h[1:5] != (6200000000, 6200000000, 201000, 8):
            raise ValueError("Unexpected checkpoint shape")
        router_hash = digest(args.model / native.LONG_NAME)
        if router_hash != '37628773bb389aaca249061ad58c5e701257369477c1cf3773b26c0f090be769':
            raise ValueError("Unexpected router identity")
        if (args.model / native.SHORT_NAME).stat().st_size != 42452251279:
            raise ValueError("Unexpected native table size")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as out:
            for r in rows:
                context = r['tokens']
                model.ask('R')
                model.ask('A ' + ' '.join(map(str, context)))
                weights, distances = model.features('P', 4096)
                record = {'id': r['id'], 'split': r['split'], 'category': r.get('category'),
                          'context_sha256': hashlib.sha256(json.dumps(context, separators=(',', ':')).encode()).hexdigest(),
                          'target': r['target'], 'router_active_tokens': len(weights),
                          'router_match_distances': distances}
                original_history = model.history
                for name, route, history in [('counts_current', weights, original_history),
                                              ('counts_short', {}, 0.0)]:
                    model.history = history
                    probability = model.plan(context, route)[0]
                    top = model.top(context, NAME, route, set(), {}, 1.0, k=1, verify=(completed == 0))
                    candidates = sorted(set(context) | {r['target'], top[0][0]})
                    probs = {str(t): probability(t) for t in candidates}
                    if not all(math.isfinite(p) and 0 < p <= 1 for p in probs.values()):
                        raise ValueError("Invalid native probability")
                    record[name] = {'probabilities': probs, 'top_token': top[0][0],
                                    'top_probability': top[0][2], 'target_probability': probability(r['target'])}
                model.history = original_history
                out.write(json.dumps(record, sort_keys=True) + '\n')
                completed += 1
                if completed % 100 == 0:
                    out.flush()
                    print(json.dumps({'completed': completed, 'total': len(rows), 'elapsed_s': time.perf_counter()-start}), flush=True)
        receipt = {
            'schema': 'counts-native-pointer-cache-v1', 'cases': completed,
            'dataset_sha256': digest(args.dataset), 'source_sha256': digest(Path(__file__)),
            'cache_sha256': digest(args.output), 'elapsed_s': time.perf_counter()-start,
            'checkpoint_revision': native.EXPECTED, 'checkpoint_manifest_revision': '66578b21cb433b4a2d3a7ea1b2689fb82b5c2ad9',
            'native_table_bytes': 42452251279, 'native_table_reread_for_full_hash': False,
            'router_sha256': router_hash, 'profile': profile,
            'counts_current': 'Original Discount 32 Plus table, fitted old router and prompt frequency mixture',
            'counts_short': 'Same native table and fitted discount factor; old router and prompt frequency mixture disabled',
            'target_available_to_router': False,
            'first_case_global_argmax_and_normalization_verified': True,
            'source_hashes': {p.name: digest(p) for p in [args.runtime/'runtime6200.py', args.runtime/'exact_short.py',
                                                       args.decoder/'discount_plus.py', args.decoder/'profile.json', args.learned]},
            'scope': 'Single next-token probabilities, not multi-token chat performance; no checkpoint changes.'
        }
        args.receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
        print(json.dumps({'done': True, 'cases': completed, 'cache_sha256': receipt['cache_sha256'], 'elapsed_s': receipt['elapsed_s']}), flush=True)
    finally:
        model.proc.terminate()
        model.proc.wait(timeout=5)
        model.m.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--decoder', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--learned', type=Path, required=True)
    run(p.parse_args())
