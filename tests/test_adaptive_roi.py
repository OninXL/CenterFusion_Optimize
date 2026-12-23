"""Run from the project root with PYTHONPATH=src python -m unittest discover -s tests."""

import unittest
from types import SimpleNamespace

import _init_paths
import numpy as np
import torch

from config import config, updateConfig
from dataset.generic_dataset import GenericDataset
from model.decode import fusionDecode
from model.losses import UncertaintyDepthLoss
from utils.pointcloud import (
    adaptiveHalfWidth, cvtPcDepthToHeatmap, depthHalfExtent,
    drawFrustums, getDistanceThresh, outputCalibration,
)


class AdaptiveROITest(unittest.TestCase):
    def test_camera_matrix_and_center_use_same_grid(self):
        camera = np.array([[1200, 0, 800, 0], [0, 1200, 450, 0], [0, 0, 1, 0]])
        affine = np.array([[0.125, 0, -20], [0, 0.125, 2]])
        grid = outputCalibration(camera, affine)
        self.assertEqual(camera[0, 2], 800)
        center = np.array([[[130., 40.]]])  # 1200 px in the original image
        alpha = np.array([[0.25]])
        dims = np.array([[[1., 2., 4.]]])
        yaw = alpha + np.arctan2(400., 1200.)
        expected = depthHalfExtent(dims, yaw)
        for convert in (np.asarray, torch.as_tensor):
            value = getDistanceThresh(*map(convert, (grid[None], center, dims, alpha)))
            np.testing.assert_allclose(value, expected)

    def test_same_margin_and_clamps(self):
        for convert in (np.asarray, torch.as_tensor):
            widths = adaptiveHalfWidth(convert([0.2, 1., 2.]), convert([0.1, 1., 6.]), config.MODEL)
            np.testing.assert_allclose(widths, [1., 3., 10.])

    def test_border_and_velocity(self):
        radar = np.zeros((3, 8, 8), np.float32)
        radar[:, 2, 0] = [12., -4., 3.]
        radar[:, 2, -1] = [10., 5., -6.]
        for convert in (np.asarray, torch.as_tensor):
            hm = convert(np.zeros_like(radar))
            cvtPcDepthToHeatmap(hm, convert(radar), 11., [-2, 0, 4, 4], 2., 60.)
            np.testing.assert_allclose(hm[:, 2, 1], [0.2, -4., 3.])
            self.assertEqual(float(hm[:, :, -1].sum()), 0.)
            self.assertEqual(radar[0, 2, 0], 12.)

    def test_batched_frustums_match_sequential_drawing(self):
        radar = torch.zeros(3, 3, 9, 11)
        radar[0, :, 2, 1] = torch.tensor([12., 4., 8.])
        radar[0, :, 2, 3] = torch.tensor([12., 5., 9.])
        radar[0, :, 5, 5] = torch.tensor([24., 6., 10.])
        radar[1, :, 0, 0] = torch.tensor([12., -2., 4.])
        boxes = torch.tensor([
            [-2., -2., 4., 4.], [0., 0., 8., 8.], [3., 1., 3., 4.],
            [12., 0., 15., 6.], [0., 0., 8., 8.]
        ]).repeat(3, 4, 1)
        depth = torch.tensor([12., 12., 12., 12., 24.]).repeat(3, 4).unsqueeze(-1)
        widths = torch.ones_like(depth[..., 0])
        expected = torch.zeros_like(radar)
        for i in range(len(radar)):
            for j, box in enumerate(boxes[i]):
                cvtPcDepthToHeatmap(
                    expected[i], radar[i], depth[i, j], box, widths[i, j], 60.
                )
        result = drawFrustums(radar, boxes, depth, widths, 60.)
        torch.testing.assert_close(result, expected, atol=0, rtol=0)
        self.assertEqual(result[0, 1, 1, 1].item(), 4.)
        self.assertEqual(result[0, 1, 4, 4].item(), 6.)
        empty = torch.zeros_like(radar)
        torch.testing.assert_close(drawFrustums(empty, boxes, depth, widths, 60.), empty)

    def test_empty_batch_no_scale_gradient(self):
        log_b = torch.ones(1, 1, 2, 2, requires_grad=True)
        mask = torch.zeros(1, 1, 1)
        l1, nll = UncertaintyDepthLoss()(
            torch.ones_like(log_b), mask, torch.zeros(1, 1, dtype=torch.long), mask, log_b
        )
        self.assertEqual((l1.item(), nll.item()), (0., 0.))
        nll.backward()
        self.assertEqual(log_b.grad.abs().sum().item(), 0.)

    def test_no_confidence_penalty(self):
        out = {k: torch.zeros(1, n, 2, 2) for k, n in {
            "reg": 2, "widthHeight": 2, "depth2": 1, "rotation2": 8,
            "dimension": 3, "amodal_offset": 2, "nuscenes_att": 8, "velocity": 3,
        }.items()}
        out["heatmap"] = torch.tensor([[[[0.9, 0.], [0., 0.]]]])
        out["uncertainty"] = torch.full_like(out["heatmap"], 5.)
        self.assertAlmostEqual(fusionDecode([out], K=1)["scores"].item(), 0.9)

    def test_flip_does_not_change_cached_labels(self):
        ann = {"bbox": [5, 4, 3, 2], "amodal_center": [6, 5], "velocity_cam": [1, 2, 3]}
        flipped = GenericDataset.flipAnnotations(None, [ann], 20)[0]
        self.assertEqual(flipped["velocity_cam"], [-1, 2, 3])
        self.assertEqual(ann["amodal_center"], [6, 5])
        self.assertEqual(ann["bbox"][0], 5)

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            updateConfig(config.clone(), SimpleNamespace(opts=["MODEL.FRUSTUM_ADAPTIVE", "True"]))


if __name__ == "__main__":
    unittest.main()
