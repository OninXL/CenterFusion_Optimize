"""Soft radar association on individual returns and training-only proposal mixing."""

import unittest
from types import SimpleNamespace

import _init_paths
import numpy as np
import torch

from config import config, updateDatasetAndModelConfig
from model.networks.detectHeads import CenterFusionHead
from model.networks.softAssociation import SoftAssociation
from utils.pointcloud import getPcFrustumHeatmap, packRadarPoints


class SoftAssociationTest(unittest.TestCase):
    def setUp(self):
        self.cfg = config.clone()
        self.cfg.MODEL.K = 1
        self.module = SoftAssociation(4, self.cfg)
        self.features = torch.ones(1, 4, 8, 8)
        self.output = {
            "heatmap": torch.zeros(1, 1, 8, 8),
            "reg": torch.zeros(1, 2, 8, 8),
            "widthHeight": torch.full((1, 2, 8, 8), 4.0),
            "depth": torch.full((1, 1, 8, 8), 30.0),
            "uncertainty": torch.zeros(1, 1, 8, 8),
            "dimension": torch.zeros(1, 3, 8, 8),
            "rotation": torch.zeros(1, 8, 8, 8),
        }
        self.output["heatmap"][0, 0, 3, 3] = 0.9
        self.calib = torch.eye(3, 4).unsqueeze(0)
        self.points = torch.tensor([[[3., 4., 30., 2., 3., 1.],
                                     [3., 4., 31., 5., 6., 2.],
                                     [7., 4., 30., 8., 9., 3.]]])

    def test_normalization_and_matching(self):
        with torch.no_grad():
            self.module.semantic_gain.zero_()
        proposals, _ = self.module.proposals(self.output, self.calib, None)
        mean, confidence, weights = self.module.associate(self.features, self.points, *proposals)
        self.assertAlmostEqual(weights.sum().item(), 1., places=6)
        self.assertGreater(weights[0, 0, 0], weights[0, 0, 1])
        self.assertEqual(weights[0, 0, 2], 0.)
        self.assertGreater(confidence.item(), 0.5)
        self.assertTrue(30 < mean[0, 0, 0] * 60 < 31)
        self.assertTrue(2 < mean[0, 0, 1] < 5)
        radar, _ = self.module(self.features, self.points[:, :1], self.output, self.calib)
        torch.testing.assert_close(radar[0, :, 3, 3], torch.tensor([0.5, 2., 3.]))

    def test_padding_empty_and_background(self):
        for points in (self.points[:, :0], torch.zeros_like(self.points),
                       torch.full_like(self.points, float("nan")),
                       torch.tensor([[[3., 4., 59., 5., 4., 0.]]])):
            radar, confidence = self.module(self.features, points, self.output, self.calib)
            self.assertEqual(radar.count_nonzero().item(), 0)
            self.assertEqual(confidence.count_nonzero().item(), 0)
            radar.sum().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.module.parameters()))

    def test_semantic_gradient(self):
        torch.manual_seed(8)
        features = torch.randn_like(self.features)
        radar, _ = self.module(features, self.points, self.output, self.calib)
        radar.sum().backward()
        for layer in (self.module.query, self.module.key[-1]):
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0.)

    def test_gt_only_affects_training(self):
        self.cfg.TRAIN.SOFT_GT_PROB = 1.0
        targets = {
            "target": {"bboxes": torch.tensor([[[1., 1., 5., 5.]]]),
                       "heatCenters": torch.tensor([[[3., 3.]]])},
            "mask": torch.ones(1, 1),
            "depth": torch.tensor([[[10.]]]),
            "roi_extent": torch.ones(1, 1, 1),
        }
        train_map, _ = self.module.train()(self.features, self.points, self.output, self.calib, targets)
        self.assertEqual(train_map.count_nonzero().item(), 0)
        eval_map, _ = self.module.eval()(self.features, self.points, self.output, self.calib, targets)
        self.assertGreater(eval_map.count_nonzero().item(), 0)
        no_gt, _ = self.module(self.features, self.points, self.output, self.calib)
        torch.testing.assert_close(eval_map, no_gt)

    def test_refinement_preserves_hard_support_and_fallback(self):
        self.cfg.MODEL.SOFT_REFINE_ONLY = True
        self.cfg.MODEL.FRUSTUM_ADAPTIVE = True
        radar = torch.zeros(1, 3, 8, 8)
        self.module.eval()
        empty, _ = self.module(self.features, self.points, self.output, self.calib, pc_dep=radar)
        self.assertEqual(empty.count_nonzero().item(), 0)
        radar[0, :, 3, 3] = torch.tensor([30., 1., 2.])
        fallback, _ = self.module(self.features, self.points[:, :0], self.output,
                                  self.calib, pc_dep=radar)
        refined, _ = self.module(self.features, self.points, self.output,
                                 self.calib, pc_dep=radar)
        torch.testing.assert_close(fallback[0, :, 3, 3], torch.tensor([0.5, 1., 2.]))
        self.assertGreater(refined[0, 1, 3, 3], 2.)
        torch.testing.assert_close(fallback[:, 0] > 0, refined[:, 0] > 0)

    def test_overlap_uses_stronger_proposal(self):
        boxes = torch.tensor([[[1., 1., 5., 5.], [1., 1., 5., 5.]]])
        owner = self.module._owners(boxes, torch.tensor([[0.8, 0.3]]), (8, 8))
        self.assertEqual(owner[0, 3, 3], 1)
        self.assertEqual(owner[0, 0, 0], 0)

    def test_velocity_finetune_only_updates_velocity_and_association(self):
        cfg = self.cfg
        cfg.MODEL.SOFT_ASSOCIATION = True
        cfg.MODEL.SOFT_REFINE_ONLY = True
        cfg.MODEL.SOFT_VELOCITY_ONLY = True
        cfg.MODEL.FRUSTUM_ADAPTIVE = True
        cfg.TRAIN.UNCERTAINTY_LOSS = True
        cfg.TRAIN.FUSION_ONLY = True
        updateDatasetAndModelConfig(cfg, SimpleNamespace(num_categories=10))
        head = CenterFusionHead(4, cfg)
        for name, parameter in head.named_parameters():
            self.assertEqual(parameter.requires_grad, name.startswith(("velocity.", "association.")))
        radar = torch.zeros(1, 3, 8, 8)
        radar[:, 0] = 0.5
        with torch.no_grad():
            out = head.eval()(self.features, radar, self.calib, radar_points=self.points)
            hard = getPcFrustumHeatmap(out, radar, self.calib, cfg)
            reference = torch.cat((self.features, hard), 1)
            for name in ("nuscenes_att", "rotation2"):
                torch.testing.assert_close(out[name], getattr(head, name)(reference))
            torch.testing.assert_close(out["depthMap"], head.depth2(reference))

    def test_point_layout(self):
        xy = np.array([[1, 2], [2, 3], [20, 30]])
        pts = np.arange(36).reshape(18, 2)
        result = packRadarPoints(xy, pts, 3)
        np.testing.assert_equal(result[0], [1, 2, 20, 16, 18, 10])
        np.testing.assert_equal(result[2], np.zeros(6))


if __name__ == "__main__":
    unittest.main()
