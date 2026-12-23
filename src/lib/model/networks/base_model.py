# ------------------------------------------------------------------------------
# Portions of this code are from
# CenterFusion (https://github.com/mrnabati/CenterFusion)
# Copyright (c) 2020 Ramin Nabati
# Licensed under the MIT License
# ------------------------------------------------------------------------------
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
from torch import nn, fx

import tune_mode_convbn
from .detectHeads import CenterFusionHead


class BaseModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def build_detection_head(self, image_channels):
        # Keep the checkpoint prefix used by the CenterFusion weight mapper.
        self.detectHead_0 = CenterFusionHead(image_channels, self.config)

    def transform(self, m: nn.Module) -> torch.nn.Module:
        """
        Code from https://pytorch.org/docs/stable/fx.html
        """
        graphModel: fx.GraphModule = fx.symbolic_trace(m)
        tune_mode_convbn.turn_on_efficient_conv_bn_eval_for_single_model(graphModel)
        graphModel.recompile()
        return graphModel

    def img2feats(self, x):
        raise NotImplementedError

    def forward(self, x, pc_dep, calib, *, pc_hm=None, radar_points=None, targets=None):
        """Fuse RGB images with projected radar [depth, vx, vz] at stride 4.

        Soft association consumes individual projected radar points. Hard
        association uses the training heatmap or the predicted frustums.
        """
        if pc_dep is None or calib is None:
            raise ValueError("CenterFusion requires radar pc_dep and camera calib")
        batch, _, height, width = x.shape
        if pc_dep.shape != (batch, 3, height // 4, width // 4):
            raise ValueError("pc_dep must have shape (batch, 3, image_height/4, image_width/4)")
        if calib.shape != (batch, 3, 4):
            raise ValueError("calib must have shape (batch, 3, 4)")
        uses_gt = self.training and not (
            self.config.TRAIN.FUSION_ONLY or self.config.MODEL.SOFT_ASSOCIATION
        )
        if uses_gt and (pc_hm is None or pc_hm.shape != pc_dep.shape):
            raise ValueError("Training requires pc_hm with the same shape as pc_dep")

        features = self.img2feats(x)
        return [self.detectHead_0(
            features, pc_dep, calib, pc_hm=pc_hm, radar_points=radar_points, targets=targets
        )]
