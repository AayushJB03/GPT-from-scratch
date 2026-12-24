import unittest

import torch
from torch.nn import functional as F

from compare import validation_nats
from model import GPT, GPTConfig


class ValidationScoringTests(unittest.TestCase):
    @torch.inference_mode()
    def test_batched_scoring_matches_token_by_token(self):
        for context in (1, 4):
            model = GPT(GPTConfig(vocab_size=8, block_size=context, n_embd=8, n_head=2, n_layer=1))
            for prefix, targets in (([5], [1]), ([5], [1, 2, 3, 4, 5]), ([1, 2, 3, 4, 5], [0, 1])):
                with self.subTest(context=context, prefix=prefix, targets=targets):
                    expected = 0.0
                    history = prefix.copy()
                    for target in targets:
                        logits, _ = model(torch.tensor([history[-context:]]))
                        expected += F.cross_entropy(logits[:, -1], torch.tensor([target])).item()
                        history.append(target)
                    self.assertAlmostEqual(validation_nats(model, prefix, targets), expected, places=5)
