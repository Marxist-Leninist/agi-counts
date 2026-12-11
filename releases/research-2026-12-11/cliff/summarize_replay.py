"""Summarize archived model scores and recheck small local memory controls.

Only the standard library is required. This never loads or runs a checkpoint.
"""
import io
import json
from pathlib import Path
import sys
import unittest

import test_history_controls as controls
import test_window_cliff


def summarize():
    root = Path(__file__).resolve().parent
    suite = unittest.TestSuite([
        unittest.defaultTestLoader.loadTestsFromModule(controls),
        unittest.defaultTestLoader.loadTestsFromModule(test_window_cliff),
    ])
    log = io.StringIO()
    result = unittest.TextTestRunner(stream=log).run(suite)
    if not result.wasSuccessful():
        sys.stderr.write(log.getvalue())
        raise SystemExit(1)

    patch = json.loads((root / 'recorded/patch.json').read_text())
    reference = patch['unigram_bpt']
    n = 64 * len(patch['distance'])
    labels = {
        'strict_weighted': 'Full-history addition, weight 64 overlay',
        'strict': 'Full-history addition, one-count overlay',
        'weighted': 'Original decoder, weight 64 overlay',
        'once': 'Original decoder, one-count overlay',
    }
    ranking = []
    for key, label in labels.items():
        correct = sum(row['correct'][key] for row in patch['distance'])
        bits = sum(row['bits'][key] for row in patch['distance']) / len(patch['distance'])
        index = 50 * correct / n + 50 * max(0.0, min(1.0, 1 - bits / reference))
        ranking.append({'method': label, 'correct': correct, 'total': n,
                        'bits_per_target': bits, 'combined_index': index})
    ranking.sort(key=lambda x: -x['combined_index'])
    for rank, row in enumerate(ranking, 1):
        row['rank'] = rank

    data = controls.fixture()
    pairs = controls.pairs_at_gap(data, 8)
    conflicts = [(q, pairs[(i + 1) % 64][1]) for i, (q, _) in enumerate(pairs)]
    conflict_model = controls.HistoryCounts().fit(pairs + conflicts)
    changed_model = controls.HistoryCounts().fit(conflicts)
    decisions = {mode: controls.heldout_decisions(data, mode) for mode in ['strict', 'gap']}
    return {
        'schema': 'counts.replay.audit.v1',
        'source_archive_sha256': 'b596b3445a2afdc3bc196e6da7832718ed582136057acfa038eca14f84f03996',
        'model_run_repeated': False,
        'historical_checkpoint_results': {
            'evidence': 'Archived patch.json, aggregate model-run receipt',
            'independent_associations': 64,
            'gap_conditions': len(patch['distance']),
            'reference_bits_per_target': reference,
            'index_formula': '50*accuracy_fraction + 50*clip(1-bits/reference,0,1)',
            'ranking': ranking,
        },
        'locally_reexecuted_checks': {
            'evidence': 'Unchanged archived HistoryCounts source; regenerated token fixture; no checkpoint scoring',
            'unit_tests_passed': result.testsRun,
            'conflicting_contexts_abstained': sum(conflict_model.vote(q) is None for q, _ in pairs),
            'rebuilt_changed_bindings_correct': sum(changed_model.vote(q) == y for q, y in conflicts),
            'heldout_triple_fields': ['cases', 'votes_cast', 'correct_decisions_including_required_abstentions'],
            'heldout': decisions,
            'gap_unwanted_votes_nonpositive': sum(decisions['gap'][k][1] for k in ['ambiguous', 'negative', 'unknown']),
            'nonpositive_cases': sum(decisions['gap'][k][0] for k in ['ambiguous', 'negative', 'unknown']),
        },
        'limits': [
            'Same 64 associations replayed across gap conditions; not held-out reasoning.',
            'Full-history layer is programmed exact memory, not a learned semantic selector.',
            'No-vote decisions are not full-decoder output accuracy.',
            'Per-row model traces were not archived for the distance/history/partial sweeps.',
            'Local tests do not independently verify archived checkpoint loss, accuracy or timing.',
        ],
    }


if __name__ == '__main__':
    print(json.dumps(summarize(), indent=2))
