"""Numerical checks for the reconstruction. No optimization steps are run."""
import math
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from afec import cluster_cup, discrepancy, enhancement_maps, pseudo_masks, select_gate
from dataloaders.RIGA_dataloader import calculateCompact
from losses.cpcl import cpcl
from losses.facl import anchor_loss, facl


class AdaptationTests(unittest.TestCase):
    def test_domain_and_image_gates(self):
        self.assertEqual(select_gate([0.3])[1], 3.0)
        self.assertEqual(select_gate([4, 4.1, 4.2])[1], 0.6)
        features = torch.tensor([[[[0., 0.], [1., 1.]]]]).repeat(2, 1, 1, 1)
        head = torch.nn.ConvTranspose2d(1, 2, 2, stride=2)
        with torch.no_grad():
            head.weight.fill_(1)
            head.bias.fill_(-0.5)
            logits = head(features)
            p, e = enhancement_maps(logits, features)
            self.assertTrue(torch.isfinite(discrepancy(head, logits, features, p, e)).all())
            args = SimpleNamespace(balance=0.5, entropy_cutoff=0.5, iterations=10)
            masks = list(pseudo_masks(head, logits, features, [0., 4.], 3., args))
        for mask in masks:
            np.testing.assert_array_equal(mask > 0, logits[0, 0].numpy() > 0)
            self.assertTrue((mask[2:] == 128).all())

    def test_degenerate_cluster(self):
        p = torch.tensor([[0.1, 0.8]])
        mask = cluster_cup(torch.zeros(1, 1, 2), p, torch.ones_like(p),
                           torch.zeros(1, 2, 2, 2), 0.5, 5)
        self.assertTrue(torch.equal(mask, p > 0.5))

    def test_each_positive_has_its_own_denominator(self):
        vectors = torch.tensor([[[1., 0.]] * 3 + [[0., 1.]] * 2])
        labels = torch.tensor([[0, 0, 0, 1, 1]])
        loss = anchor_loss(vectors, labels, 1.0)
        expected = (3 * math.log1p(2 / math.e) + 2 * math.log1p(3 / math.e)) / 5
        self.assertAlmostEqual(loss.item(), expected, places=6)
        self.assertEqual(anchor_loss(vectors, labels * 0, 1.0).item(), 0.)

    def test_priors_and_gradients(self):
        labels = np.zeros((16, 16), dtype=np.uint8)
        self.assertEqual(calculateCompact(labels), [0., 0.])
        labels[2:14, 2:14] = 255
        labels[5:10, 5:10] = 128
        priors = torch.tensor([calculateCompact(labels)])
        self.assertTrue((priors > 0).all())
        masks = torch.tensor((labels > 0).astype(int) + (labels == 128))[None, None]
        logits = torch.zeros(1, 2, 16, 16, requires_grad=True)
        features = torch.randn(1, 4, 8, 8, requires_grad=True)
        clinical = cpcl(logits, masks, priors)
        contrast = facl(features, masks, 64, 0.1)
        grads = torch.autograd.grad(clinical + 0.1 * contrast, (logits, features))
        for grad in grads:
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)


if __name__ == '__main__':
    unittest.main()
