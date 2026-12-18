from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch

from .utils import topk, nms, transposeAndGetFeature


def fusionDecode(outputs, outputSize=(112, 200), K=100):
    """Decode the stride-4 CenterFusion output without changing either stage."""
    (output,) = outputs
    heatmap = nms(output["heatmap"])
    height, width = heatmap.shape[-2:]
    scores, indices, classes, ys, xs = topk(heatmap, K=K)

    # Preserve the original ranking of tied detections.
    scores, order = torch.topk(scores, K, dim=-1)
    indices = indices.gather(1, order)
    xs = xs.gather(1, order) / width
    ys = ys.gather(1, order) / height

    def gather(name):
        return transposeAndGetFeature(output[name], indices)

    # The uncertainty head estimates a distance scale for association only.
    # Keep the classification scores comparable to the CenterFusion baseline.

    centers = torch.stack((xs, ys), dim=-1)
    box_centers = torch.stack((xs * outputSize[1], ys * outputSize[0]), dim=-1)
    box_centers = box_centers + gather("reg")
    half_size = gather("widthHeight").clamp_min(0) / 2
    return {
        "scores": scores,
        "classIds": classes.gather(1, order).float(),
        "centers": centers,
        "bboxes": torch.cat((box_centers - half_size, box_centers + half_size), dim=-1),
        "depth": gather("depth2"),
        "rotation": gather("rotation2"),
        "dimension": gather("dimension"),
        "amodal_offset": gather("amodal_offset"),
        "nuscenes_att": gather("nuscenes_att"),
        "velocity": gather("velocity"),
    }
