import unittest

from window_cliff import SuffixCounter, cases, evaluate


class WindowBoundaryTests(unittest.TestCase):
    def test_eight_token_key_includes_id_only_before_boundary(self):
        r, _ = evaluate(suffix_lengths=[7, 8])
        rows = {x["shared_tokens"]: x for x in r["ranking"]}
        self.assertEqual(rows[7]["distinct_max_order_keys"], 64)
        self.assertEqual(rows[7]["correct"], 64)
        self.assertEqual(rows[8]["distinct_max_order_keys"], 1)
        self.assertEqual(rows[8]["correct"], 1)
        self.assertEqual(rows[8]["deterministic_key_only_max_correct"], 1)
        self.assertEqual(rows[8]["answer_bits_per_token"], 6.0)

    def test_uniform_extra_replay_does_not_restore_lost_identity(self):
        a, _ = evaluate(suffix_lengths=[7, 8], weight=1)
        b, _ = evaluate(suffix_lengths=[7, 8], weight=64)
        self.assertEqual(a["ranking"], b["ranking"])

    def test_shifted_window_moves_boundary(self):
        r, _ = evaluate(max_order=9, suffix_lengths=[8, 9])
        rows = {x["shared_tokens"]: x for x in r["ranking"]}
        self.assertEqual(rows[8]["correct"], 64)
        self.assertEqual(rows[9]["correct"], 1)

    def test_new_identifier_is_not_solved_by_replay(self):
        model = SuffixCounter(8)
        data = cases(64, 7)
        for row in data:
            model.observe(row["context_token_ids"], row["target_token_id"])
        query = [9999] + data[0]["context_token_ids"][1:]
        self.assertEqual(len(model.distribution(query)), 64)
        self.assertNotIn(9998, model.distribution(query))


if __name__ == "__main__":
    unittest.main()
