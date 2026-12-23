from yacs.config import CfgNode as CN

_Cfg = CN()
_Cfg.NAME = 'CenterFusion'

_Cfg.CUDNN = CN()
_Cfg.CUDNN.BENCHMARK = True
_Cfg.CUDNN.DETERMINISTIC = False
_Cfg.CUDNN.ENABLED = True

_Cfg.GPUS = (0,)              # -1 for CPU
_Cfg.WORKERS = 4
_Cfg.DEBUG = 0                # 0: no debug, 1: show debug images, 2: save debug images
_Cfg.EVAL = False             # only evaluate the val split and quit
_Cfg.RANDOM_SEED = 0
_Cfg.MIXED_PRECISION = False  # FP16 training
_Cfg.CONF_THRESH = 0.3        # confidence threshold for visualization
_Cfg.WANDB_RESUME = True      # resume wandb run by run_id if possible
_Cfg.WANDB_RESUBMIT = False   # resubmit wandb run by run_id if possible

_Cfg.DATASET = CN()
_Cfg.DATASET.DATASET = 'nuscenes'   # ["nuscenes"]
_Cfg.DATASET.ROOT = 'data/'
_Cfg.DATASET.RANDOM_CROP = False    # random crop data augmentation from CornerNet
_Cfg.DATASET.MAX_CROP = True        # used when the training dataset has inbalanced aspect ratios
_Cfg.DATASET.SHIFT = 0.2            # shift augmentation factor
_Cfg.DATASET.SCALE = 0              # scale augmentation factor
_Cfg.DATASET.ROTATE = 0             # rotation augmentation factor
_Cfg.DATASET.FLIP = 0.5             # flip augmentation factor
_Cfg.DATASET.COLOR_AUG = True       # color augmenation from CornerNet
_Cfg.DATASET.TRAIN_SPLIT = 'train'  # ['train','mini_train']
_Cfg.DATASET.VAL_SPLIT = 'mini_val' # ['val','mini_val','test']
_Cfg.DATASET.MAX_PC = 1000                 # maximum number of points in the point cloud
_Cfg.DATASET.MAX_PC_DIST = 60.0            # remove points beyond max_pc_dist (meters)
_Cfg.DATASET.PC_Z_OFFSET = 0.0             # raise all Radar points in z direction
_Cfg.DATASET.PC_ROI_METHOD = 'pillars'     # pillars or heatmap
_Cfg.DATASET.PILLAR_DIMS = (1.5,0.2,0.2)   # Radar pillar dimensions (h,w,l)
_Cfg.DATASET.DECOUPLE_REP = False          # decouple representation of 3D objects from MonoFlex
_Cfg.DATASET.HEATMAP_REP = "2d"            # ["2d", "3d"]

_Cfg.MODEL = CN()
_Cfg.MODEL.LOAD_DIR = ''
_Cfg.MODEL.ARCH = "dla"                 # DLA-34 backbone
_Cfg.MODEL.FREEZE_BACKBONE = False      # freeze the backbone network and only train heads
_Cfg.MODEL.NORM_EVAL = False            # freeze the backbone batchnorm during training
_Cfg.MODEL.DEFREEZE = -1                # number of epochs to defreeze backbone (-1 disable)
# CenterFusion always associates radar points with camera detections.
_Cfg.MODEL.FRUSTUM_ADAPTIVE = False     # adaptive ROI half-width: size term + k * sigma (needs TRAIN.UNCERTAINTY_LOSS)
_Cfg.MODEL.FRUSTUM_SIGMA_K = 2.0        # k in thr = size/2 + k * exp(log_sigma); Laplace coverage 1 - exp(-k)
_Cfg.MODEL.FRUSTUM_THRESH_MIN = 1.0     # lower clamp of ROI half-width (meters)
_Cfg.MODEL.FRUSTUM_THRESH_MAX = 10.0    # upper clamp of ROI half-width (meters)
_Cfg.MODEL.FRUSTUM_ALIGN_TRAIN = False  # train-time ROI mimics inference: noisy GT depth + (size + k*b) half-width (needs FRUSTUM_ADAPTIVE)
_Cfg.MODEL.FRUSTUM_TRAIN_SIGMA_REL = 0.05  # simulated Laplace scale b = rel * depth (stands in for exp(uncertainty) in the dataloader)
_Cfg.MODEL.SOFT_ASSOCIATION = False   # score projected radar points individually
_Cfg.MODEL.SOFT_VELOCITY_ONLY = False  # route soft features only to the velocity head
_Cfg.MODEL.SOFT_REFINE_ONLY = False  # use soft features only where hard and soft maps agree on occupancy
_Cfg.MODEL.SOFT_RADAR_STD = 0.5       # effective measurement noise in meters
_Cfg.MODEL.SOFT_NULL_SCORE = 0.1      # minimum evidence for accepting a match
_Cfg.MODEL.K = 100                      # max number of output objects
_Cfg.MODEL.INPUT_SIZE = (448, 800)

_Cfg.MODEL.DLA = CN()
_Cfg.MODEL.DLA.TRAIN_DLA_UP = False  # keep DLAUp trainable during backbone freezing
_Cfg.MODEL.DLA.TRAIN_IDA_UP = False  # keep the final IDAUp trainable during backbone freezing
_Cfg.MODEL.DLA.NODE = "DeformConv"      # [DeformConv | GlobalConv | Conv]

_Cfg.LOSS_WEIGHTS = CN()
_Cfg.LOSS_WEIGHTS.HEATMAP = 1.          # keypoint heatmaps
_Cfg.LOSS_WEIGHTS.AMODAL_OFFSET = 1.    # keypoint local offsets
_Cfg.LOSS_WEIGHTS.DIMENSION_2D = 0.1    # 2d bounding box size
_Cfg.LOSS_WEIGHTS.DEPTH = 1.            # depthloss weight for depth
_Cfg.LOSS_WEIGHTS.DIMENSION_3D = 1.     # 3d bounding box size
_Cfg.LOSS_WEIGHTS.ROTATION = 1.         # orientation
_Cfg.LOSS_WEIGHTS.NUSCENES_ATT = 1.     # nuscenes attribute
_Cfg.LOSS_WEIGHTS.VELOCITY = 1.         # velocity

_Cfg.TRAIN = CN()
_Cfg.TRAIN.BATCH_SIZE = 26
_Cfg.TRAIN.SHUFFLE = True           # shuffle training dataloader
_Cfg.TRAIN.EPOCHS = 60
_Cfg.TRAIN.WARM_EPOCHS = 5          # Gradually warm-up(increase) learning rate
_Cfg.TRAIN.RESUME = False
_Cfg.TRAIN.OPTIMIZER = 'adam'
_Cfg.TRAIN.LR = 2.5e-4
_Cfg.TRAIN.DLA_UP_LR_MULT = 1.0     # scale the DLAUp learning rate
_Cfg.TRAIN.IDA_UP_LR_MULT = 1.0     # scale the final aggregation layer's learning rate
_Cfg.TRAIN.UNCERTAINTY_LR_MULT = 1.0  # optional faster learning for the new scale head
_Cfg.TRAIN.LR_STEP = (50,)          # drop learning rate step
_Cfg.TRAIN.CHECKPOINT_STEPS = 0     # optional rolling Lightning checkpoint during long epochs
_Cfg.TRAIN.SAVE_INTERVALS = 10      # interval to save model
_Cfg.TRAIN.VAL_INTERVALS = 10       # number of epochs to run validation
_Cfg.TRAIN.LR_SCHEDULER = "StepLR"     # ['CLR', 'StepLR']
_Cfg.TRAIN.ASSOCIATION_LR_MULT = 1.0  # learning rate multiplier for the new query/key module
_Cfg.TRAIN.SOFT_GT_PROB = 0.0         # per-image GT proposal probability for soft association
_Cfg.TRAIN.SOFT_GT_PROB_FINAL = -1.0  # final probability; -1 keeps SOFT_GT_PROB fixed
_Cfg.TRAIN.FUSION_ONLY = False      # train the second stage on frozen first-stage proposals
_Cfg.TRAIN.UNCERTAINTY_LOSS = False # enable aleatoric uncertainty loss

_Cfg.TEST = CN()
_Cfg.TEST.BATCH_SIZE = 1
_Cfg.TEST.OFFICIAL_EVAL = False # use official evaluation script
