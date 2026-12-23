import torch
from torch import nn

from config.utils import FUSION_HEADS
from model.utils import initConv2dWeights, sigmoidDepth
from utils import pointcloud as pc
from .softAssociation import SoftAssociation


class SigmoidHeatmap(nn.Module):
    def forward(self, x):
        return torch.clamp(x.sigmoid_(), min=1e-4, max=1 - 1e-4)


class CenterFusionHead(nn.Module):
    """Predict camera proposals, associate radar returns, then refine in 3D."""

    def __init__(self, image_channels, config):
        super().__init__()
        self.config = config
        self.first_stage = tuple(name for name in config.heads if name not in FUSION_HEADS)
        for name, outputs in config.heads.items():
            channels = image_channels + 3 if name in FUSION_HEADS else image_channels
            head = self._make_head(channels, config.head_conv[name], outputs, name)
            if config.TRAIN.FUSION_ONLY and (
                name in self.first_stage or (config.MODEL.SOFT_VELOCITY_ONLY and name != "velocity")
            ):
                head.requires_grad_(False)
            self.add_module(name, head)
        if config.MODEL.SOFT_ASSOCIATION:
            self.association = SoftAssociation(image_channels, config)

    @staticmethod
    def _make_head(channels, widths, outputs, name):
        layers = []
        for i, width in enumerate(widths):
            kernel = 3 if i == 0 else 1
            layers.extend([
                nn.Conv2d(channels, width, kernel, padding=kernel // 2),
                nn.ReLU(inplace=True),
            ])
            channels = width
        layers.append(nn.Conv2d(channels, outputs, 1))
        if name == "heatmap":
            nn.init.constant_(layers[-1].bias, -4.6)
            return nn.Sequential(*layers, SigmoidHeatmap())

        head = nn.Sequential(*layers)
        initConv2dWeights(head)
        if name == "uncertainty":
            # The original checkpoint lacks this head. Start with b = exp(0) = 1 m.
            nn.init.zeros_(head[-1].weight)
        return head

    def forward(self, imgFeatures, pc_dep, calib, *, pc_hm=None, radar_points=None, targets=None):
        y = {name: getattr(self, name)(imgFeatures) for name in self.first_stage}
        y["depth"] = sigmoidDepth(y["depth"])
        y["calib"] = calib

        model_cfg = self.config.MODEL
        velocity_features = None
        if model_cfg.SOFT_ASSOCIATION:
            hard_map = None
            if model_cfg.SOFT_VELOCITY_ONLY:
                hard_map = pc.getPcFrustumHeatmap(y, pc_dep, calib, self.config)
            soft_map, y["match_confidence"] = self.association(
                imgFeatures, radar_points, y, calib, targets, pc_dep=pc_dep, hard_map=hard_map
            )
            if model_cfg.SOFT_VELOCITY_ONLY:
                pc_hm = hard_map
                velocity_features = torch.cat((imgFeatures, soft_map), dim=1)
                y["velocity_pc_hm"] = soft_map
            else:
                pc_hm = soft_map
        elif not self.training or self.config.TRAIN.FUSION_ONLY:
            pc_hm = pc.getPcFrustumHeatmap(y, pc_dep, calib, self.config)

        fused = torch.cat((imgFeatures, pc_hm), dim=1)
        for name in FUSION_HEADS:
            inputs = velocity_features if name == "velocity" and velocity_features is not None else fused
            y[name] = getattr(self, name)(inputs)

        y["depthMap"] = y["depth2"]
        y["depth2"] = sigmoidDepth(y["depth2"])
        y["pc_hm_in"] = pc_dep[:, :1]
        y["pc_hm"] = y["pc_hm_out"] = pc_hm[:, :1]
        return y
