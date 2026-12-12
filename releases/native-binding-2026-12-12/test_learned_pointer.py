import io
import unittest
import torch

from learned_pointer import (FEATURES, InternalPointer, gold_log_probability,
                             mixture_argmax, token_feature)


class InternalModelChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def model(self):
        torch.manual_seed(41)
        return InternalPointer().eval()

    def test_all_nonpadding_positions_have_probability(self):
        model = self.model()
        x = torch.randn(2, 9, FEATURES)
        mask = torch.tensor([[False]*7+[True]*2, [False]*9])
        logp, gate = model(x, mask)
        self.assertEqual(tuple(logp.shape), (2, 9))
        self.assertTrue(torch.allclose(logp.exp().sum(-1), torch.ones(2), atol=1e-6))
        self.assertTrue(torch.isfinite(logp[~mask]).all())
        self.assertTrue(torch.isneginf(logp[mask]).all())
        self.assertEqual(tuple(gate.shape), (2,))

    def test_masked_padding_change_cannot_change_prediction(self):
        model = self.model()
        x = torch.randn(1, 6, FEATURES)
        mask = torch.tensor([[False, False, False, True, True, True]])
        first = model(x, mask)
        x[:, 3:] = torch.randn_like(x[:, 3:])*1000
        second = model(x, mask)
        self.assertTrue(torch.allclose(first[0][:, :3], second[0][:, :3], atol=1e-6))
        self.assertTrue(torch.allclose(first[1], second[1], atol=1e-6))

    def test_repeated_tokens_sum_mass_and_gradient(self):
        raw = torch.tensor([[0.2, -0.1, 0.4]], requires_grad=True)
        logp = raw.log_softmax(-1)
        gate = torch.tensor([-.4], requires_grad=True)
        ids = torch.tensor([[20, 30, 20]])
        target = torch.tensor([20])
        native = torch.tensor([.1], dtype=torch.float64)
        log_gold = gold_log_probability(logp, gate, ids, target, native, True)
        wanted = (1-gate.sigmoid())*(logp[:, 0].exp()+logp[:, 2].exp())+gate.sigmoid()*.1
        self.assertTrue(torch.allclose(log_gold.exp(), wanted.double(), atol=1e-7))
        (-log_gold.mean()).backward()
        self.assertTrue(torch.isfinite(raw.grad).all())
        self.assertTrue(torch.isfinite(gate.grad).all())
        self.assertGreater(raw.grad.abs().sum().item(), 0.)

    def test_sparse_mixture_argmax_matches_full_vocabulary(self):
        full = [.05, .4, .1, .2, .25]
        native = {"probabilities": {str(i): p for i, p in enumerate(full)}, "top_token": 1}
        tokens, positions = [0, 2, 0, 3], [.1, .2, .3, .4]
        for weight in (0., .01, .3, .8, 1.):
            pred, _ = mixture_argmax(tokens, positions, native, weight)
            pointer = [0.]*len(full)
            for t, p in zip(tokens, positions):
                pointer[t] += p
            dense = [(1-weight)*p+weight*c for p, c in zip(pointer, full)]
            expected = max(range(len(full)), key=lambda t: (dense[t], -t))
            self.assertEqual(pred, expected)

    def test_target_only_cache_entry_is_not_extra_candidate(self):
        native = {"probabilities": {"1": .1, "2": .15, "3": .4, "99": .2}, "top_token": 3}
        pred, scores = mixture_argmax([1, 2], [.5, .5], native, .5)
        self.assertNotIn(99, scores)
        self.assertIn(pred, {1, 2, 3})

    def test_save_load_and_same_weight_memory_off_identity(self):
        model = self.model()
        x = torch.randn(2, 4, FEATURES)
        mask = torch.zeros(2, 4, dtype=torch.bool)
        before = model(x, mask)
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        restored = InternalPointer().eval()
        restored.load_state_dict(torch.load(buffer, weights_only=True))
        after = restored(x, mask)
        self.assertTrue(torch.equal(before[0], after[0]))
        self.assertTrue(torch.equal(before[1], after[1]))
        ids = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
        targets = torch.tensor([2, 3])
        zero = gold_log_probability(before[0], before[1], ids, targets, torch.tensor([.1, .2]), False)
        changed_native = gold_log_probability(before[0], before[1]*100, ids, targets, torch.tensor([.8, .9]), False)
        self.assertTrue(torch.equal(zero, changed_native))

    def test_unseen_token_features_are_defined_without_fitting(self):
        self.assertTrue(torch.equal(token_feature(197321), token_feature(197321)))
        self.assertFalse(torch.equal(token_feature(197321), token_feature(197322)))
        self.assertFalse(token_feature(197321).requires_grad)
        self.assertEqual(tuple(token_feature(197321).shape), (FEATURES,))


if __name__ == "__main__":
    unittest.main()
