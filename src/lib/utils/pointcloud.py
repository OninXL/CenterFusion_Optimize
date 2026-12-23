from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from nuscenes.utils.data_classes import RadarPointCloud
from nuscenes.utils.geometry_utils import view_points, transform_matrix
from functools import reduce
from typing import Tuple, Dict
import math
import os.path as osp
import torch
import numpy as np
from pyquaternion import Quaternion

from model.utils import topk, transposeAndGetFeature


def packRadarPoints(pc_2d, pc_3d, max_points):
    """Pack actual returns [u, v, camera z, vx, vz, RCS] on the output grid."""
    count = min(pc_2d.shape[1], max_points)
    points = np.zeros((max_points, 6), dtype=np.float32)
    points[:count, :3] = pc_2d[:3, :count].T
    points[:count, 3:] = pc_3d[[8, 9, 5], :count].T
    return points


def map_pointcloud_to_image(pc, cam_intrinsic, img_shape=(1600, 900)):
    """
    Map point cloud from camera coordinates to the image

    :param pc (PointCloud): point cloud in vehicle or global coordinates
    :param cam_cs_record (dict): Camera calibrated sensor record
    :param img_shape: shape of the image (width, height)
    :param coordinates (str): Point cloud coordinates ('vehicle', 'global')
    :return points (nparray), depth, mask: Mapped and filtered points with depth and mask
    """

    if isinstance(pc, RadarPointCloud):
        points = pc.points[:3, :]
    else:
        points = pc

    (width, height) = img_shape
    depths = points[2, :]

    ## Take the actual picture
    points = view_points(points[:3, :], cam_intrinsic, normalize=True)

    ## Remove points that are either outside or behind the camera.
    mask = np.ones(depths.shape[0], dtype=bool)
    mask = np.logical_and(mask, depths > 0)
    mask = np.logical_and(mask, points[0, :] > 1)
    mask = np.logical_and(mask, points[0, :] < width - 1)
    mask = np.logical_and(mask, points[1, :] > 1)
    mask = np.logical_and(mask, points[1, :] < height - 1)
    points = points[:, mask]
    points[2, :] = depths[mask]

    return points, mask


## A RadarPointCloud class where Radar velocity values are correctly
# transformed to the target coordinate system
class RadarPointCloudWithVelocity(RadarPointCloud):
    @classmethod
    def rotate_velocity(cls, pointcloud, transform_matrix):
        n_points = pointcloud.shape[1]
        third_dim = np.zeros(n_points)
        pc_velocity = np.vstack((pointcloud[[8, 9], :], third_dim, np.ones(n_points)))
        pc_velocity = transform_matrix.dot(pc_velocity)

        ## in camera coordinates, x is right, z is front
        pointcloud[[8, 9], :] = pc_velocity[[0, 2], :]

        return pointcloud

    @classmethod
    def from_file_multisweep(
        cls,
        nusc: "NuScenes",
        sample_rec: Dict,
        chan: str,
        ref_chan: str,
        nsweeps: int = 5,
        min_distance: float = 1.0,
    ) -> Tuple["PointCloud", np.ndarray]:
        """
        Return a point cloud that aggregates multiple sweeps.
        As every sweep is in a different coordinate frame, we need to map the coordinates to a single reference frame.
        As every sweep has a different timestamp, we need to account for that in the transformations and timestamps.
        :param nusc: A NuScenes instance.
        :param sample_rec: The current sample.
        :param chan: The lidar/radar channel from which we track back n sweeps to aggregate the point cloud.
        :param ref_chan: The reference channel of the current sample_rec that the point clouds are mapped to.
        :param nsweeps: Number of sweeps to aggregated.
        :param min_distance: Distance below which points are discarded.
        :return: (all_pc, all_times). The aggregated point cloud and timestamps.
        """
        # Init.
        points = np.zeros((cls.nbr_dims(), 0))
        all_pc = cls(points)
        all_times = np.zeros((1, 0))

        # Get reference pose and timestamp.
        ref_sd_token = sample_rec["data"][ref_chan]
        ref_sd_rec = nusc.get("sample_data", ref_sd_token)
        ref_pose_rec = nusc.get("ego_pose", ref_sd_rec["ego_pose_token"])
        ref_cs_rec = nusc.get(
            "calibrated_sensor", ref_sd_rec["calibrated_sensor_token"]
        )
        ref_time = 1e-6 * ref_sd_rec["timestamp"]

        # Homogeneous transform from ego car frame to reference frame.
        ref_from_car = transform_matrix(
            ref_cs_rec["translation"], Quaternion(ref_cs_rec["rotation"]), inverse=True
        )
        ref_from_car_rot = transform_matrix(
            [0.0, 0.0, 0.0], Quaternion(ref_cs_rec["rotation"]), inverse=True
        )

        # Homogeneous transformation matrix from global to _current_ ego car frame.
        car_from_global = transform_matrix(
            ref_pose_rec["translation"],
            Quaternion(ref_pose_rec["rotation"]),
            inverse=True,
        )
        car_from_global_rot = transform_matrix(
            [0.0, 0.0, 0.0], Quaternion(ref_pose_rec["rotation"]), inverse=True
        )

        # Aggregate current and previous sweeps.
        sample_data_token = sample_rec["data"][chan]
        current_sd_rec = nusc.get("sample_data", sample_data_token)
        for _ in range(nsweeps):
            # Load up the pointcloud and remove points close to the sensor.
            current_pc = cls.from_file(
                osp.join(nusc.dataroot, current_sd_rec["filename"])
            )
            current_pc.remove_close(min_distance)

            # Get past pose.
            current_pose_rec = nusc.get("ego_pose", current_sd_rec["ego_pose_token"])
            global_from_car = transform_matrix(
                current_pose_rec["translation"],
                Quaternion(current_pose_rec["rotation"]),
                inverse=False,
            )
            global_from_car_rot = transform_matrix(
                [0.0, 0.0, 0.0], Quaternion(current_pose_rec["rotation"]), inverse=False
            )

            # Homogeneous transformation matrix from sensor coordinate frame to ego car frame.
            current_cs_rec = nusc.get(
                "calibrated_sensor", current_sd_rec["calibrated_sensor_token"]
            )
            car_from_current = transform_matrix(
                current_cs_rec["translation"],
                Quaternion(current_cs_rec["rotation"]),
                inverse=False,
            )
            car_from_current_rot = transform_matrix(
                [0.0, 0.0, 0.0], Quaternion(current_cs_rec["rotation"]), inverse=False
            )

            # Fuse four transformation matrices into one and perform transform.
            trans_matrix = reduce(
                np.dot,
                [ref_from_car, car_from_global, global_from_car, car_from_current],
            )
            velocity_trans_matrix = reduce(
                np.dot,
                [
                    ref_from_car_rot,
                    car_from_global_rot,
                    global_from_car_rot,
                    car_from_current_rot,
                ],
            )
            current_pc.transform(trans_matrix)

            # Do the required rotations to the Radar velocity values
            current_pc.points = cls.rotate_velocity(
                current_pc.points, velocity_trans_matrix
            )

            # Add time vector which can be used as a temporal feature.
            time_lag = (
                ref_time - 1e-6 * current_sd_rec["timestamp"]
            )  # Positive difference.
            times = time_lag * np.ones((1, current_pc.nbr_points()))
            all_times = np.hstack((all_times, times))

            # Merge with key pc.
            all_pc.points = np.hstack((all_pc.points, current_pc.points))

            # Abort if there are no previous sweeps.
            if current_sd_rec["prev"] == "":
                break
            else:
                current_sd_rec = nusc.get("sample_data", current_sd_rec["prev"])

        return all_pc, all_times


def get_alpha(rotation):
    """
    Convert rotation to observation angle

    Args:
        rotation: rotation tensor (B, K, 8)
            [bin1_cls[0], bin1_cls[1], bin1_sin, bin1_cos,
            bin2_cls[0], bin2_cls[1], bin2_sin, bin2_cos]

    Returns:
        alpha: observation angle (B, K)
    """
    idx = rotation[..., 1] > rotation[..., 5]
    alpha1 = torch.atan2(rotation[..., 2], rotation[..., 3]) + (-0.5 * torch.pi)
    alpha2 = torch.atan2(rotation[..., 6], rotation[..., 7]) + (0.5 * torch.pi)
    alpha = alpha1 * idx.float() + alpha2 * (~idx).float()
    return alpha


def cvtAlphaToYaw(alpha, objCenterX, imgCenterX, focalLength):
    """
    Get rotation yaw by alpha + theta - 180

    Args:
        alpha : Observation angle of object, ranging [-pi..pi] (B, K)
        objCenterX : Object center x to the camera center (x-W/2), in pixels (B, K)
        imgCenterX: image center x, in pixels (B, K)
        focalLength: Camera focal length x, in pixels (K, B)

    Return:
        yaw : Rotation around Y-axis in camera coordinates [-pi..pi]
    """
    if all(
        isinstance(arg, torch.Tensor) for arg in [objCenterX, imgCenterX, focalLength]
    ):
        yaw = alpha + torch.atan2(objCenterX - imgCenterX, focalLength)
    else:
        yaw = alpha + np.arctan2(objCenterX - imgCenterX, focalLength)

    yaw[yaw > torch.pi] -= 2 * torch.pi
    yaw[yaw < -torch.pi] += 2 * torch.pi
    return yaw


def get3DCorners(dim, yaw):
    """
    Get 3D bounding box corners from its parameterization.

    Args:
        dim: 3D object dimensions [h, w, l] (B, K, 3)
        yaw: Rotation ry around Y-axis in camera coordinates [-pi..pi] (B, K)

    Return:
        corners_3d: 3D bounding box corners (B, K, 8, 3)
    """
    if isinstance(yaw, torch.Tensor):
        lib, unsqueeze, full, zeros, transpose = (
            torch,
            torch.unsqueeze,
            lambda *args, **kwargs: torch.full(*args, **kwargs, device=yaw.device),
            lambda *args, **kwargs: torch.zeros(*args, **kwargs, device=yaw.device),
            torch.permute,
        )
    else:
        lib, unsqueeze, full, zeros, transpose = (
            np,
            np.expand_dims,
            np.full,
            np.zeros,
            np.transpose,
        )

    batch, K = dim.shape[:2]
    c, s = lib.cos(yaw), lib.sin(yaw)  # (B, K)
    R = zeros((batch, K, 3, 3), dtype=lib.float32)  # (B, K, 3, 3)
    R[:, :, 0, 0] = c
    R[:, :, 0, 2] = s
    R[:, :, 1, 1] = 1
    R[:, :, 2, 0] = -s
    R[:, :, 2, 2] = c

    l, w, h = dim[:, :, 2], dim[:, :, 1], dim[:, :, 0]  # (B, K)
    x_corners = full((batch, K, 8), 0.5, dtype=lib.float32)  # (B, K, 8)
    x_corners[:, :, 2:4] *= -1
    x_corners[:, :, 6:8] *= -1
    x_corners *= unsqueeze(l, 2)  # (B, K, 8)

    y_corners = zeros((batch, K, 8), dtype=lib.float32)  # (B, K, 8)
    y_corners[:, :, 4:] = unsqueeze(h, 2) * -1

    z_corners = full((batch, K, 8), 0.5, dtype=lib.float32)  # (B, K, 8)
    z_corners[:, :, 1:3] *= -1
    z_corners[:, :, 5:7] *= -1
    z_corners *= unsqueeze(w, 2)  # (B, K, 8)

    corners = lib.stack([x_corners, y_corners, z_corners], -2)  # (B, K, 3, 8)

    corners_3d = lib.einsum(
        "lkij, lkjm->lkim", R, corners
    )  # (B, K, 3, 3) @ (B, K, 3, 8) = (B, K, 3, 8)
    corners_3d = transpose(corners_3d, (0, 1, 3, 2))  # (B, K, 8, 3)
    return corners_3d


def outputCalibration(calib, transform):
    """
    Project the camera matrix onto the same grid as the radar and boxes.
    
    Args:
        calib: The calibration matrix. (B, 3, 4)
        transform: The transformation matrix from the camera to the radar. (B, 4, 4)

    Returns:
        The projected calibration matrix. (B, 3, 4)
    """
    projected = np.array(calib, dtype=np.float32, copy=True)
    projected[:2] = transform @ projected
    return projected


def depthHalfExtent(dim, yaw):
    """
    Half the camera-z span of an oriented box with dimensions [h, w, l].
    
    Args:
        dim: The dimensions of the object. (B, K, 3)
        yaw: The rotation angle of the object. (B, K)

    Returns:
        The half-extent of the box along the camera-z axis. (B, K)
    """
    lib = torch if isinstance(yaw, torch.Tensor) else np
    return 0.5 * (
        abs(dim[..., 2] * lib.sin(yaw)) + abs(dim[..., 1] * lib.cos(yaw))
    )


def getDistanceThresh(calib, center, dim, alpha):
    """
    Use box centers and camera intrinsics expressed on the same output grid.
    
    Args:
        calib: The calibration matrix. (B, 3, 4)
        center: The center of the object. (B, K, 2)
        dim: The dimensions of the object. (B, K, 3)
        alpha(float): The rotation angle of the object. (B, K, 1)

    Returns:
        The distance threshold for frustum association. (B, K)
    """
    yaw = cvtAlphaToYaw(
        alpha.reshape(center.shape[:-1]), center[..., 0], calib[:, None, 0, 2],
        calib[:, None, 0, 0],
    )
    return depthHalfExtent(dim, yaw)


def adaptiveHalfWidth(extent, scale, cfg):
    """
    Apply the same Laplace scale margin and metric limits in both paths.
    
    Args:
        extent: The half-width of the frustum. (B, K)
        scale: The Laplace scale of the frustum. (B, K)
        cfg: The configuration object.

    Returns:
        The adaptive half-width of the frustum. (B, K)
    """
    width = extent + cfg.FRUSTUM_SIGMA_K * scale
    clip = torch.clamp if isinstance(width, torch.Tensor) else np.clip
    return clip(width, cfg.FRUSTUM_THRESH_MIN, cfg.FRUSTUM_THRESH_MAX)


def getPcFrustumHeatmap(output, pc_dep, calib, config):
    """
    Generate point cloud heatmap from the frustum association

    Args:
        output: model output
        pc_dep: point cloud depth feature map [depth, vel_x, vel_z]
        calib: calibration matrix
        config: config / options
    """
    K = config.MODEL.K
    heatmap = output["heatmap"]
    widthHeight = output["widthHeight"]

    batch = heatmap.size(0)
    _, indices, _, ys, xs = topk(heatmap, K=K)

    # Use the same subpixel center as the 2D decoder.
    reg = transposeAndGetFeature(output["reg"], indices)
    xs = xs.unsqueeze(-1) + reg[..., 0:1]
    ys = ys.unsqueeze(-1) + reg[..., 1:2]
    calib = calib.view(batch, 3, 4)

    # get estimated depths
    depth = transposeAndGetFeature(output["depth"], indices)  # B x K x (C)

    # get topk bounding boxes
    widthHeight = transposeAndGetFeature(widthHeight, indices)  # B x K x 2
    widthHeight = widthHeight.view(batch, K, 2)
    widthHeight[widthHeight < 0] = 0
    bboxes = torch.cat(
        [
            xs - widthHeight[..., 0:1] / 2,
            ys - widthHeight[..., 1:2] / 2,
            xs + widthHeight[..., 0:1] / 2,
            ys + widthHeight[..., 1:2] / 2,
        ],
        dim=2,
    )  # B x K x 4

    # get dimensions and rotation
    dimension = transposeAndGetFeature(output["dimension"], indices).view(batch, K, -1)
    rotation = transposeAndGetFeature(output["rotation"], indices).view(batch, K, -1)
    alpha = get_alpha(rotation)  # B x K
    center = torch.stack(
        [
            (bboxes[..., 0] + bboxes[..., 2]) / 2,
            (bboxes[..., 1] + bboxes[..., 3]) / 2,
        ],
        dim=2,
    )  # B x K x 2
    distanceThreshold = getDistanceThresh(calib, center, dimension, alpha)  # B x K

    # Adaptive ROI: half-width = size term + k * sigma (sigma = exp(log-scale), detached)
    if config.MODEL.FRUSTUM_ADAPTIVE:
        logSigma = transposeAndGetFeature(output["uncertainty"].detach(), indices)
        logSigma = torch.clamp(logSigma.view(batch, K), min=-10, max=10)
        sigma = torch.exp(logSigma)  # B x K, meters
        distanceThreshold = adaptiveHalfWidth(distanceThreshold, sigma, config.MODEL)

    return drawFrustums(pc_dep, bboxes, depth, distanceThreshold, config.DATASET.MAX_PC_DIST)


@torch.no_grad()
def drawFrustums(pc_dep, boxes, depth, half_width, max_dist):
    """
    Batch the nearest-return rule used by cvtPcDepthToHeatmap on a stride-4 grid.
    
    Args:
        pc_dep: point cloud depth feature map [depth, vel_x, vel_z]
        boxes: bounding boxes [x1, y1, x2, y2]
        depth: depth annotation
        half_width: distance threshold
        max_dist: maximum point cloud distance

    Returns:
        pc_hm: point cloud heatmap [depth, vel_x, vel_z]
    """
    batch, channels, height, width = pc_dep.shape
    points = pc_dep.flatten(2)
    occupied = points[:, 0] > 0
    max_points = int(occupied.sum(dim=1).max())
    if max_points == 0 or boxes.size(1) == 0:
        return torch.zeros_like(pc_dep)

    # Stable compaction preserves row-major order for returns at the same depth.
    indices = (~occupied).int().argsort(dim=1, stable=True)[:, :max_points]
    z = points[:, 0].gather(1, indices).unsqueeze(1)
    px = (indices % width).unsqueeze(1)
    py = (indices // width).unsqueeze(1)
    x1, y1, x2, y2 = boxes.unbind(-1)
    valid = (x2 > x1) & (y2 > y1) & (x2 >= 0) & (y2 >= 0) & (x1 < width) & (y1 < height)
    inside = (
        (px >= x1.floor().unsqueeze(-1)) & (px <= x2.ceil().unsqueeze(-1))
        & (py >= y1.floor().unsqueeze(-1)) & (py <= y2.ceil().unsqueeze(-1))
        & (z > 0) & ((z - depth).abs() < half_width.unsqueeze(-1))
    )
    nearest, offsets = z.expand_as(inside).masked_fill(~inside, torch.inf).min(dim=-1)
    valid = valid & nearest.isfinite()
    chosen = indices.gather(1, offsets).unsqueeze(1).expand(-1, channels, -1)
    returns = points.gather(2, chosen)
    returns[:, 0] /= max_dist

    # Match the reference's Python float arithmetic and integer slice endpoints.
    x1, y1, x2, y2 = boxes.double().unbind(-1)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    dx, dy = 0.15 * (x2 - x1), 0.15 * (y2 - y1)
    xs = torch.arange(width, device=boxes.device)
    ys = torch.arange(height, device=boxes.device)
    cols = (xs >= (cx - dx).long()[..., None]) & (xs <= (cx + dx).long()[..., None])
    rows = (ys >= (cy - dy).long()[..., None]) & (ys <= (cy + dy).long()[..., None])

    # A later proposal overwrites an earlier one in the original drawing loop.
    # Chunk the output canvas to bound temporary memory on dense batches.
    order = torch.arange(1, boxes.size(1) + 1, device=boxes.device, dtype=torch.int32) * valid
    winner = torch.zeros((batch, height, width), dtype=torch.int32, device=boxes.device)
    for start in range(0, boxes.size(1), 16):
        block = slice(start, start + 16)
        active = rows[:, block, :, None] & cols[:, block, None, :]
        latest = (active * order[:, block, None, None]).amax(dim=1)
        winner = torch.maximum(winner, latest)
    source = torch.nn.functional.pad(returns, (1, 0))
    lookup = winner.long().view(batch, 1, -1).expand(-1, channels, -1)
    return source.gather(2, lookup).view_as(pc_dep)


def cvtPcDepthToHeatmap(pc_hm, pc_dep, depth, bbox, distanceThreshold, max_pc_dist):
    """
    Frustum Association: Filter point cloud depth feature map and convert to heatmap

    Args:
        pc_hm: draw a single-depth-value rectangle that is smaller than the bounding box (output)
        pc_dep: point cloud depth feature map [depth, vel_x, vel_z]
        depth: depth annotation
        bbox: bounding box [x1, y1, x2, y2]
        distanceThreshold: distance threshold
        config: config / options

    Returns:
        None
    """
    # Negative slice offsets would wrap to the opposite image edge.
    height, width = pc_dep.shape[-2:]
    x1, y1, x2, y2 = map(float, bbox)
    if x2 <= x1 or y2 <= y1 or x2 < 0 or y2 < 0 or x1 >= width or y1 >= height:
        return
    left, top = max(0, int(x1)), max(0, int(y1))
    right, bottom = min(width, math.ceil(x2) + 1), min(height, math.ceil(y2) + 1)
    roi = pc_dep[:, top:bottom, left:right]
    z = roi[0]
    if isinstance(depth, list):
        depth = depth[0]
    valid = (z > 0) & (abs(z - depth) < distanceThreshold)
    matches = roi[:, valid]
    if matches.shape[1] == 0:
        return

    # Keep CenterFusion's nearest return and both velocity components together.
    point = matches[:, matches[0].argmin()]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    dx, dy = 0.15 * (x2 - x1), 0.15 * (y2 - y1)
    x0, xend = max(0, int(cx - dx)), min(width, int(cx + dx) + 1)
    y0, yend = max(0, int(cy - dy)), min(height, int(cy + dy) + 1)
    if x0 >= xend or y0 >= yend:
        return
    pc_hm[0, y0:yend, x0:xend] = point[0] / max_pc_dist
    pc_hm[1:, y0:yend, x0:xend] = point[1:, None, None]
