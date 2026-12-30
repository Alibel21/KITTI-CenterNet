
from pathlib import Path

# 1. 路径配置
ROOT = Path("/root/autodl-tmp/kitti_centernet")
DATA_DIR = ROOT / "datasets" / "kitti"
PRETRAINED_PATH = ROOT / "weights" / "resnet18-f37072fd.pth"
SPLIT_DIR = ROOT / "splits"
RUNS_DIR = ROOT / "runs"

# 2. 数据集配置
NUM_CLASSES = 8
TOLERANCE = 1e-5

# 输入与输出尺寸
IN_H = 384
IN_W = 1280
STRIDE = 4
OUT_H = IN_H // STRIDE
OUT_W = IN_W // STRIDE

# 单张图像最多处理的目标数
MAX_OBJS = 128

# ImageNet 图像归一化参数
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# 3. 模型配置
BACKBONE = "resnet18"
DECODER_CHANNELS = [256, 128, 64]
HEAD_CHANNELS = 64
PRETRAINED = True
FREEZE_ENCODER = False

# 4. 损失函数配置
HM_LOSS = "focal"
REG_LOSS = "l1"
WH_WEIGHT = 0.1
REG_WEIGHT = 1.0

# 5. 训练配置
EPOCHS = 70 #官方默认是 140 Epoch,配合 90、120 衰减
BATCH_SIZE = 16
WORKERS = 8
SEED = 0
AMP = True
LOG_EVERY = 50
EVAL_EVERY = 5

# 6. 优化器配置
OPTIMIZER = "adamw" ##官方使用 Adam
LR = 6.25e-5 ##官方建议按 Batch Size 线性调整学习率
WEIGHT_DECAY = None
MILESTONES = [45, 60]
GAMMA = 0.1

# 7. 数据集划分配置
SPLIT_SEED = 42
