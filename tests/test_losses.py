import unittest

import torch

from src.losses import depth_smoothness_loss


class DepthSmoothnessTest(unittest.TestCase):
    def test_constant_patches_are_independent(self):
        patches = torch.tensor([1.0, 100.0])[:, None, None].expand(2, 2, 2)
        self.assertEqual(depth_smoothness_loss(patches).item(), 0.0)

    def test_horizontal_and_vertical_differences(self):
        # Across columns: mean(1, 3) = 2. Across rows: mean(2, 4) = 3.
        patch = torch.tensor([[[1.0, 2.0], [3.0, 6.0]]], requires_grad=True)
        loss = depth_smoothness_loss(patch)
        self.assertEqual(loss.item(), 5.0)
        loss.backward()
        torch.testing.assert_close(patch.grad, torch.tensor([[[-1.0, 0.0], [0.0, 1.0]]]))
        self.assertEqual(depth_smoothness_loss(patch.expand(3, -1, -1)).item(), 5.0)

    def test_rejects_flat_or_degenerate_inputs(self):
        for shape in [(1024,), (0, 2, 2), (2, 1, 1), (2, 2, 2, 3)]:
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                depth_smoothness_loss(torch.zeros(shape))
