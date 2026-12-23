from yacs.config import CfgNode as CN
import os
import warnings


# nuScenes heads that consume image features and the three radar channels.
FUSION_HEADS = {"nuscenes_att": 8, "velocity": 3, "depth2": 1, "rotation2": 8}


def updateConfig(config, args):
    """
    Update config with args

    Args:
        config: config object
        args: yaml file path from argparser

    Returns:
        None
    """
    config.defrost()

    if getattr(args, "cfg", None) is not None:
        config.merge_from_file(args.cfg)
    config.merge_from_list(args.opts)

    model = config.MODEL
    if config.TRAIN.ASSOCIATION_LR_MULT <= 0:
        raise ValueError("ASSOCIATION_LR_MULT must be positive")
    if config.TRAIN.ASSOCIATION_LR_MULT != 1 and (
        not model.SOFT_ASSOCIATION or config.TRAIN.LR_SCHEDULER == "CLR"
    ):
        raise ValueError("ASSOCIATION_LR_MULT requires soft association with StepLR")
    if not 0 <= config.TRAIN.SOFT_GT_PROB <= 1:
        raise ValueError("SOFT_GT_PROB must be in [0, 1]")
    if config.TRAIN.SOFT_GT_PROB_FINAL != -1 and not 0 <= config.TRAIN.SOFT_GT_PROB_FINAL <= 1:
        raise ValueError("SOFT_GT_PROB_FINAL must be -1 or in [0, 1]")
    if max(config.TRAIN.SOFT_GT_PROB, config.TRAIN.SOFT_GT_PROB_FINAL) > 0 and not model.SOFT_ASSOCIATION:
        raise ValueError("Soft GT proposal probability requires SOFT_ASSOCIATION")
    if model.SOFT_VELOCITY_ONLY and not model.SOFT_REFINE_ONLY:
        raise ValueError("SOFT_VELOCITY_ONLY requires SOFT_REFINE_ONLY")
    if model.SOFT_REFINE_ONLY and not model.SOFT_ASSOCIATION:
        raise ValueError("SOFT_REFINE_ONLY requires SOFT_ASSOCIATION")
    if model.SOFT_ASSOCIATION:
        if not model.FRUSTUM_ADAPTIVE:
            raise ValueError("Soft association requires the adaptive depth scale")
        if not 0 < model.SOFT_NULL_SCORE < 1 or not 0 < model.SOFT_RADAR_STD:
            raise ValueError("Expected 0 < SOFT_NULL_SCORE < 1 and SOFT_RADAR_STD > 0")
        if config.DATASET.MAX_PC < 1:
            raise ValueError("Soft association requires MAX_PC >= 1")
        if model.FRUSTUM_ALIGN_TRAIN and max(
            config.TRAIN.SOFT_GT_PROB, config.TRAIN.SOFT_GT_PROB_FINAL
        ) == 0:
            raise ValueError("FRUSTUM_ALIGN_TRAIN requires a nonzero GT proposal probability")
    if config.TRAIN.FUSION_ONLY:
        if not model.LOAD_DIR:
            raise ValueError("FUSION_ONLY requires a trained first stage in MODEL.LOAD_DIR")
        if not model.FREEZE_BACKBONE or model.DEFREEZE != -1 or (
            model.DLA.TRAIN_DLA_UP or model.DLA.TRAIN_IDA_UP
        ):
            raise ValueError("FUSION_ONLY requires a frozen backbone and neck throughout training")
        if model.FRUSTUM_ALIGN_TRAIN and not model.SOFT_ASSOCIATION:
            raise ValueError("FUSION_ONLY uses predicted associations. Disable FRUSTUM_ALIGN_TRAIN")
    if config.TRAIN.FUSION_ONLY or model.SOFT_ASSOCIATION:
        if config.DATASET.SCALE or config.DATASET.RANDOM_CROP or config.DATASET.ROTATE:
            raise ValueError("Predicted association requires metric depth and unrotated camera axes")
    if model.FRUSTUM_ADAPTIVE and not config.TRAIN.UNCERTAINTY_LOSS:
        raise ValueError("FRUSTUM_ADAPTIVE requires TRAIN.UNCERTAINTY_LOSS")
    if model.FRUSTUM_ALIGN_TRAIN and not model.FRUSTUM_ADAPTIVE:
        raise ValueError("FRUSTUM_ALIGN_TRAIN requires FRUSTUM_ADAPTIVE")
    if not 0 < model.FRUSTUM_THRESH_MIN <= model.FRUSTUM_THRESH_MAX:
        raise ValueError("Expected 0 < FRUSTUM_THRESH_MIN <= FRUSTUM_THRESH_MAX")
    if model.FRUSTUM_SIGMA_K < 0 or model.FRUSTUM_TRAIN_SIGMA_REL < 0:
        raise ValueError("Frustum scale and margin must be non-negative")
    if config.DATASET.MAX_PC_DIST <= 0:
        raise ValueError("MAX_PC_DIST must be positive for radar normalization")
    for module in ("DLA_UP", "IDA_UP"):
        train_option = f"TRAIN_{module}"
        rate_option = f"{module}_LR_MULT"
        train_module = model.DLA[train_option]
        multiplier = config.TRAIN[rate_option]
        if multiplier <= 0:
            raise ValueError(f"{rate_option} must be positive")
        if train_module and (model.ARCH != "dla" or not model.FREEZE_BACKBONE):
            raise ValueError(f"{train_option} is an exception to FREEZE_BACKBONE for DLA")
        if multiplier != 1 and not train_module:
            raise ValueError(f"{rate_option} requires MODEL.DLA.{train_option}")
        if multiplier != 1 and config.TRAIN.LR_SCHEDULER == "CLR":
            raise ValueError(f"CLR overrides the per-group {module} learning rate")
    if config.TRAIN.UNCERTAINTY_LR_MULT <= 0:
        raise ValueError("UNCERTAINTY_LR_MULT must be positive")
    if config.TRAIN.BATCH_SIZE < len(config.GPUS) or config.TEST.BATCH_SIZE < len(config.GPUS):
        raise ValueError("Train and test batch sizes must be at least the device count")

    if config.TRAIN.WARM_EPOCHS:
        if config.TRAIN.LR_SCHEDULER != "StepLR":
            warnings.warn("Warmup epochs are only available for StepLR scheduler.")
            warnings.warn("Disabling warmup epochs...")
            config.TRAIN.WARM_EPOCHS = 0

        if config.TRAIN.RESUME:
            warnings.warn(
                "Attention: Warmup epochs enabled with resume training. This may affect the training."
            )

    if config.MODEL.LOAD_DIR == "" and config.MODEL.NORM_EVAL:
        warnings.warn(
            "Norm eval (tune mode) may affect the training if no pretrained model is loaded."
        )

    config.freeze()


def updateConfigHeads(config):
    """
    Updates the config heads based on the dataset

    Args:
        config: config object

    Returns:
        None
    """
    # Basic heads
    heads = {
        # 2D heads
        "heatmap": config.DATASET.NUM_CLASSES,
        "reg": 2,
        "widthHeight": 2,
        # 3D heads
        "depth": 1,
        "rotation": 8,
        "dimension": 3,
        "amodal_offset": 2,
    }

    heads.update(FUSION_HEADS)

    # Aleatoric uncertainty heads
    if config.TRAIN.UNCERTAINTY_LOSS:
        heads.update({"uncertainty": 1})

    config.heads = CN(heads)


def updateConfigHeadsWeights(config):
    """
    Updates the config heads weights based on their heads

    Args:
        config: config object

    Returns:
        None
    """
    # Head name -> loss weight. Note that this is NOT one-to-one with the yaml keys:
    #   reg + amodal_offset share AMODAL_OFFSET; depth + depth2 share DEPTH;
    #   rotation + rotation2 share ROTATION. The `uncertainty` head has no weight of
    #   its own: its loss is multiplied by the depth weight in GenericLoss.
    weightDict = {
        # 2D head-weights
        "heatmap": config.LOSS_WEIGHTS.HEATMAP,
        "widthHeight": config.LOSS_WEIGHTS.DIMENSION_2D,
        "reg": config.LOSS_WEIGHTS.AMODAL_OFFSET,
        # 3D head-weights
        "depth": config.LOSS_WEIGHTS.DEPTH,
        "depth2": config.LOSS_WEIGHTS.DEPTH,
        "rotation": config.LOSS_WEIGHTS.ROTATION,
        "rotation2": config.LOSS_WEIGHTS.ROTATION,
        "dimension": config.LOSS_WEIGHTS.DIMENSION_3D,
        "amodal_offset": config.LOSS_WEIGHTS.AMODAL_OFFSET,
        # other head-weights
        "nuscenes_att": config.LOSS_WEIGHTS.NUSCENES_ATT,
        "velocity": config.LOSS_WEIGHTS.VELOCITY,
    }
    config.weights = CN(weightDict)


def updateConvNumOfHeads(config):
    """
    Assigns the number of convolutions layer for each head

    Args:
        config: config object

    Returns:
        None
    """
    config.head_conv = CN({
        head: [256, 256, 256] if head in FUSION_HEADS else [256]
        for head in config.heads
    })


def updateDatasetAndModelConfig(config, dataset, output_dir=None):
    """
    Update dataset and model config with dataset

    Args:
        config: config object
        dataset: dataset object
        output_dir: final output directory

    Returns:
        None
    """
    config.defrost()

    # save config
    if output_dir is not None:
        config.OUTPUT_DIR = output_dir
        with open(os.path.join(output_dir, "config.yaml"), "w") as f:
            f.write(config.dump())

    # update config
    config.DATASET.NUM_CLASSES = dataset.num_categories
    if config.MODEL.INPUT_SIZE is None:
        config.MODEL.INPUT_SIZE = dataset.default_resolution
    config.MODEL.OUTPUT_SIZE = (
        config.MODEL.INPUT_SIZE[0] // 4,
        config.MODEL.INPUT_SIZE[1] // 4,
    )
    if not config.MODEL.FREEZE_BACKBONE:
        config.MODEL.DEFREEZE = 0

    updateConfigHeads(config)
    updateConfigHeadsWeights(config)
    updateConvNumOfHeads(config)

    config.freeze()
