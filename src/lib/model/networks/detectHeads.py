import torch
from torch import nn

from config.utils import FUSION_HEADS
from model.utils import initConv2dWeights, sigmoidDepth
from utils import pointcloud as pc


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
            if config.TRAIN.FUSION_ONLY and name in self.first_stage:
                head.requires_grad_(False)
            self.add_module(name, head)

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

    def forward(self, imgFeatures, pc_dep, calib, *, pc_hm=None):
        y = {name: getattr(self, name)(imgFeatures) for name in self.first_stage}
        y["depth"] = sigmoidDepth(y["depth"])
        y["calib"] = calib

        # Fusion-only fine-tuning uses the same predicted associations as deployment.
        if not self.training or self.config.TRAIN.FUSION_ONLY:
            pc_hm = pc.getPcFrustumHeatmap(y, pc_dep, calib, self.config)

        # Both maps are generated on the same stride-4 grid as the DLA features.
        fused = torch.cat((imgFeatures, pc_hm), dim=1)
        for name in FUSION_HEADS:
            y[name] = getattr(self, name)(fused)

        y["depthMap"] = y["depth2"]
        y["depth2"] = sigmoidDepth(y["depth2"])
        y["pc_hm_in"] = pc_dep[:, :1]
        y["pc_hm"] = y["pc_hm_out"] = pc_hm[:, :1]
        return y
