"""Object-to-return attention on projected radar points, before pillar expansion."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from model.utils import nms, topk, transposeAndGetFeature
from utils import pointcloud as pc


class SoftAssociation(nn.Module):
    """Produce a three-channel map and separate per-pixel match confidence."""

    def __init__(self, image_channels, config):
        super().__init__()
        self.config = config
        self.gt_probability = config.TRAIN.SOFT_GT_PROB
        self.query = nn.Linear(image_channels, 16)
        self.key = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 16))
        # Start close to geometry-only scoring. Limit the learned log-score correction.
        self.semantic_gain = nn.Parameter(torch.tensor(0.05))

    def proposals(self, output, calib, targets):
        """Choose GT or predicted geometry per training image. Always use predictions at eval."""
        cfg = self.config.MODEL
        scores, indices, _, ys, xs = topk(nms(output["heatmap"].detach()), K=cfg.K)

        def gather(name):
            return transposeAndGetFeature(output[name].detach(), indices).float()

        centers = torch.stack((xs, ys), -1) + gather("reg")
        size = gather("widthHeight").clamp_min(0)
        boxes = torch.cat((centers - size / 2, centers + size / 2), -1)
        depth = gather("depth").squeeze(-1)
        yaw_extent = pc.getDistanceThresh(
            calib.float(), centers, gather("dimension"), pc.get_alpha(gather("rotation"))
        )
        scale = gather("uncertainty").squeeze(-1).clamp(-10, 10).exp()
        use_gt = None
        if self.training and self.gt_probability > 0:
            if targets is None:
                raise ValueError("Mixed soft association requires training targets")
            use_gt = torch.rand((len(boxes), 1), device=depth.device) < self.gt_probability
            gt_valid, gt_idx = targets["mask"].float().topk(min(cfg.K, targets["mask"].size(1)))
            pad = cfg.K - gt_idx.size(1)
            gt_idx = F.pad(gt_idx, (0, pad))
            gt_valid = F.pad(gt_valid, (0, pad))

            def gt(tensor):
                return tensor.gather(1, gt_idx[..., None].expand(-1, -1, tensor.size(2))).float()

            gt_depth = gt(targets["depth"]).squeeze(-1)
            gt_scale = (gt_depth * cfg.FRUSTUM_TRAIN_SIGMA_REL).clamp_min(1e-3)
            if cfg.FRUSTUM_ALIGN_TRAIN:
                gt_depth = torch.distributions.Laplace(gt_depth, gt_scale).sample().clamp_min(0)
            boxes = torch.where(use_gt[..., None], gt(targets["target"]["bboxes"]), boxes)
            scores = torch.where(use_gt, gt_valid, scores)
            depth = torch.where(use_gt, gt_depth, depth)
            scale = torch.where(use_gt, gt_scale, scale)
            yaw_extent = torch.where(use_gt, gt(targets["roi_extent"]).squeeze(-1), yaw_extent)
            gt_xy = gt(targets["target"]["heatCenters"]).long()
            gt_indices = gt_xy[..., 1] * output["heatmap"].size(-1) + gt_xy[..., 0]
            indices = torch.where(use_gt, gt_indices, indices)
        return (boxes, depth, yaw_extent, scale, scores, indices), use_gt

    def associate(self, features, points, boxes, depth, extent, scale, scores, indices):
        """Return conditional means, match confidence, and normalized per-return weights."""
        cfg = self.config.MODEL
        max_dist = self.config.DATASET.MAX_PC_DIST
        points = points.float()
        finite = torch.isfinite(points).all(-1)
        points = torch.where(finite[..., None], points, 0.0)
        x, y, z, vx, vz, rcs = points.unbind(-1)
        x1, y1, x2, y2 = boxes.unbind(-1)
        width, height = x2 - x1, y2 - y1
        u = (x[:, None] - ((x1 + x2) / 2)[..., None]) / width.clamp_min(1)[..., None]
        v = (y[:, None] - ((y1 + y2) / 2)[..., None]) / height.clamp_min(1)[..., None]
        # Radar is frequently near the ground. Allow extra vertical room below the box.
        valid = ((width > 0) & (height > 0) & (depth > 0) & (scores > 0))[..., None]
        valid = valid & (finite & (z > 0) & (z <= max_dist))[:, None]
        valid = valid & (u.abs() <= 0.6) & (v >= -0.5) & (v <= 1.0)
        image_cost = (u / 0.35).square() + ((v - 0.25) / 0.48).square()

        # The head estimates Laplace b (variance 2*b^2). Allow a return on the object surface.
        residual = ((z[:, None] - depth[..., None]).abs() - extent[..., None]).clamp_min(0)
        variance = 2 * scale.square() + cfg.SOFT_RADAR_STD ** 2
        depth_cost = residual.square() / variance[..., None]
        geometry = -0.5 * (image_cost + depth_cost)

        query = self.query(transposeAndGetFeature(features, indices))
        radar = torch.stack((z / max_dist, vx / 20, vz / 20, rcs / 20), -1)
        key = self.key(radar)
        similarity = torch.bmm(F.normalize(query.float(), dim=-1),
                               F.normalize(key.float(), dim=-1).transpose(1, 2))
        logits = geometry + self.semantic_gain.tanh() * similarity
        logits = logits.masked_fill(~valid, -torch.inf)
        # Compare the strongest return with clutter independently of sweep count.
        peak = logits.amax(-1)
        confidence = torch.sigmoid(peak - math.log(cfg.SOFT_NULL_SCORE))
        # A fully masked row contributes zero and has finite gradients.
        safe = torch.where(valid.any(-1, keepdim=True), logits, 0.0)
        weights = torch.softmax(safe, dim=-1).masked_fill(~valid, 0.0)
        values = torch.stack((z / max_dist, vx, vz), -1)
        mean = torch.bmm(weights, values)
        return mean, confidence, weights

    def forward(self, features, points, output, calib, targets=None, *, pc_dep=None, hard_map=None):
        if points is None or points.ndim != 3 or points.size(0) != len(features) or points.size(-1) != 6:
            raise ValueError("Expected [B, N, 6] projected radar points (x, y, z, vx, vz, RCS)")
        if points.size(1) == 0:
            points = points.new_zeros((len(features), 1, 6))
        proposals, use_gt = self.proposals(output, calib, targets)
        boxes, _, _, _, scores, _ = proposals
        mean, confidence, _ = self.associate(features, points, *proposals)
        # Reject weak evidence without turning low confidence into a shorter range.
        active = confidence >= 0.5
        winner = self._owners(boxes, scores * confidence * active, features.shape[-2:])
        values = torch.cat((mean, confidence.unsqueeze(-1)), -1)
        values = F.pad(values.transpose(1, 2), (1, 0))
        lookup = winner.flatten(1).unsqueeze(1).expand(-1, 4, -1)
        maps = values.gather(2, lookup).view(len(features), 4, *features.shape[-2:])
        soft = maps[:, :3].to(features.dtype)
        if self.config.MODEL.SOFT_REFINE_ONLY:
            if pc_dep is None:
                raise ValueError("Soft refinement requires the projected radar map")
            with torch.no_grad():
                hard = hard_map
                if hard is None:
                    hard = pc.getPcFrustumHeatmap(output, pc_dep, calib, self.config)
                if use_gt is not None:
                    _, depth, extent, scale, _, _ = proposals
                    gt_map = pc.drawFrustums(
                        pc_dep, boxes, depth.unsqueeze(-1),
                        pc.adaptiveHalfWidth(extent, scale, self.config.MODEL),
                        self.config.DATASET.MAX_PC_DIST,
                    )
                    hard = torch.where(use_gt[:, :, None, None], gt_map, hard)
            overlap = (hard[:, :1] > 0) & (soft[:, :1] > 0)
            return torch.where(overlap, soft, hard), maps[:, 3:] * overlap
        return soft, maps[:, 3:]

    @staticmethod
    @torch.no_grad()
    def _owners(boxes, priority, shape):
        """Keep the highest scoring matched object in overlapping center patches."""
        height, width = shape
        x1, y1, x2, y2 = boxes.unbind(-1)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        dx, dy = (x2 - x1) * 0.15, (y2 - y1) * 0.15
        x = torch.arange(width, device=boxes.device)
        y = torch.arange(height, device=boxes.device)
        cols = (x >= (cx - dx).floor()[..., None]) & (x <= (cx + dx).floor()[..., None])
        rows = (y >= (cy - dy).floor()[..., None]) & (y <= (cy + dy).floor()[..., None])
        best = priority.new_zeros((len(boxes), height, width))
        winner = torch.zeros_like(best, dtype=torch.long)
        for start in range(0, boxes.size(1), 16):
            block = slice(start, start + 16)
            mask = rows[:, block, :, None] & cols[:, block, None, :]
            strength, index = (priority[:, block, None, None] * mask).max(1)
            winner = torch.where(strength > best, index + start + 1, winner)
            best = torch.maximum(strength, best)
        return winner
