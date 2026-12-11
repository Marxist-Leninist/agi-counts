"""Local memory/fixture checks. No checkpoint is loaded or scored."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
import struct
import sys
import unittest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'recorded'))
from history_counts import HistoryCounts


def fixture():
    return json.loads(gzip.decompress((ROOT / 'fixtures/tokenized-replay.json.gz').read_bytes()))


def pairs_at_gap(data, gap):
    tail = next(x['tokens'] for x in data['endings'] if len(x['tokens']) == gap)
    return [(x['context'][:3] + tail, x['target']) for x in data['records']]


def heldout_decisions(data, mode):
    model = HistoryCounts().fit(pairs_at_gap(data, 8))
    result = {}
    for case in data['edgecases']:
        values = result.setdefault(case['kind'], [0, 0, 0])
        vote = model.vote(case['context'], mode)
        values[0] += 1
        values[1] += int(vote is not None)
        values[2] += int(vote == case['target'])
    return result


class RecordedHistoryControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixture()
        cls.pairs = pairs_at_gap(cls.data, 8)

    def test_archived_sources_and_ordered_training_input(self):
        manifest = json.loads((ROOT / 'SOURCE_MANIFEST.json').read_text())
        for directory, key in [('recorded', 'recorded_files'), ('vendor', 'recovered_vendor_files')]:
            for name, digest in manifest[key].items():
                self.assertEqual(hashlib.sha256((ROOT / directory / name).read_bytes()).hexdigest(), digest)
        derived = manifest['derived_fixture']
        self.assertEqual(hashlib.sha256((ROOT / derived['path']).read_bytes()).hexdigest(), derived['sha256'])
        native = json.loads((ROOT / 'recorded/native.json').read_text())
        rows = [x for x in native['rows'] if x['kind'] == 'replay']
        packed = b''.join(struct.pack('<B' + str(len(x['observed']) + 1) + 'I', len(x['observed']), *x['observed'], x['target']) for x in rows)
        self.assertEqual(hashlib.sha256(packed).hexdigest(), native['input_hash'])
        self.assertEqual(len(rows), 64)
        self.assertEqual(len({x['target'] for x in rows}), 64)
        self.assertEqual([(x['observed'], x['target']) for x in rows], [(x['context'], x['target']) for x in self.data['records']])

    def test_real_token_fixture_has_seven_to_eight_key_collision(self):
        for gap, expected in [(7, 64), (8, 1)]:
            groups = defaultdict(Counter)
            for context, target in pairs_at_gap(self.data, gap):
                groups[tuple(context[-8:])][target] += 64
            self.assertEqual(len(groups), expected)
            self.assertEqual(sum(max(counts.values()) for counts in groups.values()) // 64, expected)

    def test_exact_replay_survives_serialization_and_record_order(self):
        shuffled = list(self.pairs)
        random.Random(229187).shuffle(shuffled)
        for rows in [self.pairs, list(reversed(self.pairs)), shuffled]:
            model = HistoryCounts.loads(HistoryCounts().fit(rows).dumps())
            self.assertTrue(all(model.vote(q) == y for q, y in self.pairs))

    def test_all_conflicting_identical_contexts_abstain(self):
        conflicts = [(q, self.pairs[(i + 1) % 64][1]) for i, (q, _) in enumerate(self.pairs)]
        model = HistoryCounts.loads(HistoryCounts().fit(self.pairs + conflicts).dumps())
        self.assertTrue(all(model.vote(q) is None for q, _ in self.pairs))

    def test_rebuilding_changed_bindings_returns_changed_answers(self):
        changed = [(q, self.pairs[(i + 1) % 64][1]) for i, (q, _) in enumerate(self.pairs)]
        model = HistoryCounts().fit(self.pairs)
        model.fit(changed)
        self.assertTrue(all(model.vote(q) == y for q, y in changed))
        self.assertTrue(all(model.vote(q) != y for q, y in self.pairs))

    def test_unknown_records_paraphrases_and_negative_controls(self):
        recorded = json.loads((ROOT / 'recorded/patch.json').read_text())['heldout']
        for mode in ['strict', 'gap']:
            observed = heldout_decisions(self.data, mode)
            self.assertEqual(observed, {kind: values[mode] for kind, values in recorded.items()})
        strict = heldout_decisions(self.data, 'strict')
        self.assertEqual(strict['positive'], [512, 0, 0])
        self.assertEqual(strict['unknown'], [256, 0, 256])

    def test_off_switch_and_nonmutating_extra_vote(self):
        model = HistoryCounts().fit(self.pairs)
        for context, target in self.pairs:
            existing = {target: 0.25}
            self.assertIs(model.augment(context, existing, 'off'), existing)
            self.assertEqual(model.augment(context, existing), {target: 1.25})
            self.assertEqual(existing, {target: 0.25})

    def test_full_context_fallback_and_context_limit(self):
        model = HistoryCounts().fit(self.pairs + [([9, 8], 7)])
        self.assertFalse(model.branch)
        self.assertTrue(all(model.vote(q) == y for q, y in self.pairs))
        self.assertEqual(model.vote([9, 8]), 7)
        self.assertIsNone(model.vote([9, 8, 0]))
        long_context = [1] * 4096
        self.assertEqual(HistoryCounts().fit([(long_context, 2)]).vote(long_context), 2)
        with self.assertRaises(ValueError):
            HistoryCounts().fit([(long_context + [1], 2)])


if __name__ == '__main__':
    unittest.main()
