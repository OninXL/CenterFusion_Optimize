import torch

from model.losses import (
    FastFocalLoss,
    RegWeightedL1Loss,
    BinRotLoss,
    WeightedBCELoss,
    UncertaintyDepthLoss,
    DecoupledLoss,
)


class GenericLoss(torch.nn.Module):
    def __init__(self, config, num_classes):
        super(GenericLoss, self).__init__()
        self.focalLoss = FastFocalLoss()
        self.L1Loss = RegWeightedL1Loss()
        self.binRotLoss = BinRotLoss()
        self.bceLoss = WeightedBCELoss()
        self.config = config
        self.num_classes = num_classes

        # Losses from ClusterFusion
        if config.TRAIN.UNCERTAINTY_LOSS:
            self.uncertainty = UncertaintyDepthLoss()
        if config.DATASET.DECOUPLE_REP:
            self.decoupledLoss = DecoupledLoss()

    def gatherLayerdata(self, data, layerMask):
        """
        Gather layer data by layer mask

        Args:
            data (Tensor): shape(B, C, [Optional: T])
            layerMask (Tensor): shape(B, C)

        Return:
            (Tensor): shape(data.shape)
        """
        assert data.shape[:2] == layerMask.shape

        while len(data.shape) > len(layerMask.shape):
            layerMask = layerMask.unsqueeze(-1)
        layerMask = layerMask.expand_as(data)

        return data.where(layerMask, torch.zeros_like(data))

    def forward(self, outputs, batch):
        """
        Compute the weighted sum of all head losses.

        Args:
            outputs (list of dict): one dict per output layer (currently only 1),
                each holding the head outputs, see CenterFusionHead.forward
            batch (dict): targets from the dataset (heatmap{i}, mask, depth, ...)

        Return:
            total (Tensor): sum(loss_i * config.weights[i]) / len(outputs)
            losses (dict): per-head loss values for logging. NOTE: in training with an
                uncertainty head, losses["depth"] logs the plain L1, while `total`
                uses the uncertainty-attenuated loss (see UncertaintyDepthLoss).

        Weights come from config.weights, built in config/utils.py
        (updateConfigHeadsWeights). Several heads share one yaml weight there.
        """
        # Initialize losses
        zero = torch.tensor(0.0).to(outputs[0]["heatmap"].device)
        losses = {head: zero.clone() for head in self.config.heads}
        losses["total"] = zero.clone()

        # Calculate losses by each layer
        self.build_targets(batch, len(outputs))
        for i, output in enumerate(outputs):

            layerMask = batch["layerMask"][:, i]
            layerBatchClassIds = self.gatherLayerdata(batch["classIds"], layerMask)

            # Calculate center output indices
            centerOutputInt = self.gatherLayerdata(
                batch["target"]["heatCenters"], layerMask
            )
            device = output["heatmap"].device
            outputSize = torch.tensor(self.config.MODEL.OUTPUT_SIZE).to(device)
            layerOutputSize = torch.tensor(output["heatmap"].shape[-2:]).to(device)
            scaleFactor = layerOutputSize / outputSize
            centerLayerInt = (centerOutputInt * scaleFactor).long()
            layerBatchIndices = (
                centerLayerInt[:, :, 1] * layerOutputSize[1] + centerLayerInt[:, :, 0]
            )

            # =============== Class and position loss ===============
            heatmapLoss = self.focalLoss(
                output["heatmap"],
                batch[f"heatmap{i}"],
                layerBatchIndices,
                self.gatherLayerdata(batch["mask"], layerMask),
                layerBatchClassIds,
            )
            losses["heatmap"] += heatmapLoss
            losses["total"] += heatmapLoss * self.config.weights["heatmap"]

            # ==================== Depth Loss ====================
            for depthHead in ["depth", "depth2"]:
                depthLossArgs = {
                    "output": output[depthHead],
                    "mask": self.gatherLayerdata(
                        batch["mask"].unsqueeze(-1).expand_as(batch["depth"]),
                        layerMask,
                    ),
                    "ind": layerBatchIndices,
                    "target": self.gatherLayerdata(batch["depth"], layerMask),
                }

                # Association uses pre-fusion depth. Its scale must not fit depth2 errors.
                if depthHead == "depth" and self.training and self.config.TRAIN.UNCERTAINTY_LOSS:
                    uncertainty = torch.clamp(output["uncertainty"], min=-10, max=10)
                    depthLoss, uncertaintyLoss = self.uncertainty(
                        **depthLossArgs, uncertainty=uncertainty
                    )
                    losses["total"] += uncertaintyLoss * self.config.weights["depth"]

                else:
                    depthLoss = self.L1Loss(**depthLossArgs)
                    losses["total"] += depthLoss * self.config.weights[depthHead]

                losses[depthHead] += depthLoss

            # ==================== Regression Loss ====================
            regression_heads = [
                "reg",
                "widthHeight",
                "dimension",
                "amodal_offset",
                "velocity",
            ]
            if self.config.DATASET.DECOUPLE_REP and "amodal_offset" in output:
                regression_heads.remove("amodal_offset")
                decoupledLoss = self.decoupledLoss(
                    output["amodal_offset"],
                    self.gatherLayerdata(
                        batch["mask"].unsqueeze(-1).expand_as(batch["amodal_offset"]),
                        layerMask,
                    ),
                    layerBatchIndices,
                    self.gatherLayerdata(batch["amodal_offset"], layerMask),
                    truncMask=self.gatherLayerdata(
                        batch["truncMask"]
                        .unsqueeze(-1)
                        .expand_as(batch["amodal_offset"]),
                        layerMask,
                    ),
                )
                losses["amodal_offset"] += decoupledLoss
                losses["total"] += decoupledLoss * self.config.weights["amodal_offset"]

            for head in regression_heads:
                if head in output:
                    regressionLoss = self.L1Loss(
                        output[head],
                        self.gatherLayerdata(
                            batch["mask"].unsqueeze(-1).expand_as(batch[head]),
                            layerMask,
                        ),
                        layerBatchIndices,
                        self.gatherLayerdata(batch[head], layerMask),
                    )
                    losses[head] += regressionLoss
                    losses["total"] += regressionLoss * self.config.weights[head]

            for rotHead in ["rotation", "rotation2"]:
                rotationLoss = self.binRotLoss(
                    output[rotHead],
                    self.gatherLayerdata(batch["mask"], layerMask),
                    layerBatchIndices,
                    self.gatherLayerdata(batch["rotbin"], layerMask),
                    self.gatherLayerdata(batch["rotres"], layerMask),
                )
                losses[rotHead] += rotationLoss
                losses["total"] += rotationLoss * self.config.weights[rotHead]

            if "nuscenes_att" in output:
                attLoss = self.bceLoss(
                    output["nuscenes_att"],
                    self.gatherLayerdata(batch["nuscenes_att_mask"], layerMask),
                    layerBatchIndices,
                    self.gatherLayerdata(batch["nuscenes_att"], layerMask),
                )
                losses["nuscenes_att"] += attLoss
                losses["total"] += attLoss * self.config.weights["nuscenes_att"]

        losses["total"] /= len(outputs)
        return losses["total"], losses

    def build_targets(self, batch, nLayers):
        """
        Separate targets into different layers, according to their distance to the object
        Results are stored in batch["heatmaps"] and batch["layerMask"]

        Args:
            batch (dict): batch data
            nLayers (int): number of layers

        Return:
            None
        """
        outputArea = self.config.MODEL.OUTPUT_SIZE[0] * self.config.MODEL.OUTPUT_SIZE[1]
        bboxAreaPercents = (
            torch.prod(batch["widthHeight"], dim=2) / outputArea
        )  # (B, max_objs)
        # sizeThresh = [0, 0.0013, 0.0038, 0.0134] # Q1-Q3
        sizeThresh = [[0, 0.0018, 0.0085][l] for l in range(nLayers)]
        batch_size, max_objs = batch["widthHeight"].shape[:2]
        mask = torch.zeros(
            (batch_size, 0, max_objs), dtype=torch.bool, device=batch["image"].device
        )
        for i in range(nLayers):
            thresh = sizeThresh[i : i + 2]
            if len(thresh) == 1:
                mask_ = (bboxAreaPercents > thresh[0]).squeeze(-1)
            else:
                mask_ = (
                    (bboxAreaPercents > thresh[0]) & (bboxAreaPercents < thresh[1])
                ).squeeze(-1)
            mask = torch.cat((mask, mask_[:, None]), dim=1)

        batch["layerMask"] = mask
