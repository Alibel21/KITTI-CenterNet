
import math

import torch
import torch.nn as nn
from torchvision.models import resnet18

import config


# ============================================================
# 1. Ultralytics DCAS 官方代码中的基础模块
#    来源：ultralytics/nn/modules.py
# ============================================================

def autopad(k, p=None, d=1):
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [
            d * (x - 1) + 1 for x in k
        ]

    if p is None:
        p = k // 2 if isinstance(k, int) else [
            x // 2 for x in k
        ]

    return p


class Conv(nn.Module):
    """Standard convolution + BatchNorm + SiLU."""

    default_act = nn.SiLU()

    def __init__(self, c1, c2, k=1, s=1, p=None,g=1, d=1, act=True):
        super().__init__()

        self.conv = nn.Conv2d(
            c1, c2, k, s,
            autopad(k, p, d),
            groups=g,
            dilation=d,
            bias=False
        )

        self.bn = nn.BatchNorm2d(c2)

        self.act = (
            self.default_act
            if act is True
            else act
            if isinstance(act, nn.Module)
            else nn.Identity()
        )

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        return self.act(self.conv(x))


class Bottleneck(nn.Module):
    """Official DCAS repository Bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()

        c_ = int(c2 * e)

        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)

        self.add = shortcut and c1 == c2

    def forward(self, x):
        if self.add:
            return x + self.cv2(self.cv1(x))

        return self.cv2(self.cv1(x))


class C2f(nn.Module):
    """Official DCAS repository C2f."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5): #e是通道缩放系数，用于计算中间分支基准通道数
        super().__init__()

        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        self.m = nn.ModuleList(
            Bottleneck(
                self.c,
                self.c,
                shortcut,
                g,
                k=((3, 3), (3, 3)),
                e=1.0
            )
            for _ in range(n)
        )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)

        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)

        return self.cv2(torch.cat(y, 1))


# ============================================================
# 2. CenterNet Detection Head
#    保留原模型实现
# ============================================================

def make_head(in_channels,out_channels,mid_channels=config.HEAD_CHANNELS):
    return nn.Sequential(
        nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        nn.Conv2d(mid_channels, out_channels, kernel_size=1)
    )


# ============================================================
# 3. CenterNet + TFFS
# ============================================================

class CenterNet(nn.Module):

    def __init__(
        self,
        num_classes=config.NUM_CLASSES,
        pretrained=config.PRETRAINED,
        freeze_encoder=config.FREEZE_ENCODER
    ):
        super().__init__()

        # ----------------------------------------------------
        # A. ResNet18 Encoder
        # 保留原来的 Sequential 组织方式和参数名称
        # ----------------------------------------------------

        backbone = resnet18(weights=None)

        if pretrained:
            if not config.PRETRAINED_PATH.exists():
                raise FileNotFoundError(
                    f"Pretrained weights not found: "
                    f"{config.PRETRAINED_PATH}"
                )

            backbone.load_state_dict(
                torch.load(
                    config.PRETRAINED_PATH,
                    map_location="cpu"
                )
            )

        self.encoder = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4
        )

        self.freeze_encoder = freeze_encoder

        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

        # ----------------------------------------------------
        # B. 原 Decoder Stage 1
        # 保留原来的卷积结构和参数
        #
        # Layer4: 512 × H/32 × W/32
        # 输出:   256 × H/16 × W/16
        # ----------------------------------------------------

        decoder_stage1 = []

        in_channels = 512
        out_channels = 256

        decoder_stage1.extend([
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(out_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ])

        self.decoder = nn.Sequential(*decoder_stage1)

        # ----------------------------------------------------
        # C. TFFS: P4 / 1/16
        #
        # High: Decoder Stage 1, 256 channels
        # Mid:  Layer3, 256 channels
        # Low:  Layer2 -> Conv(s=2), 256 channels
        #
        # Concat: 256 + 256 + 256 = 768
        # C2f: 768 -> 256
        # ----------------------------------------------------

        self.down_p4 = Conv(128, 256, k=3, s=2)

        self.fuse_p4 = C2f(768, 256, n=3)

        # ----------------------------------------------------
        # D. TFFS: P3 / 1/8
        #
        # High: P4 -> Upsample, 256 channels
        # Mid:  Layer2, 128 channels
        # Low:  Layer1 -> Conv(s=2), 128 channels
        #
        # Concat: 256 + 128 + 128 = 512
        # C2f: 512 -> 128
        # ----------------------------------------------------

        self.down_p3 = Conv(64, 128, k=3, s=2)

        self.fuse_p3 = C2f(512, 128, n=3)

        # ----------------------------------------------------
        # E. TFFS: P2 / 1/4
        #
        # High: P3 -> Upsample, 128 channels
        # Mid:  Layer1, 64 channels
        # Low:  Stem -> Conv(s=2), 64 channels
        #
        # Concat: 128 + 64 + 64 = 256
        # C2f: 256 -> 64
        # ----------------------------------------------------
        self.down_p2 = Conv(64, 64, k=3, s=2)
        self.fuse_p2 = C2f(256, 64, n=3)

        # Nearest-neighbor upsampling
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

        # ----------------------------------------------------
        # Detection Heads
        # ----------------------------------------------------
        self.hm_head = make_head(config.DECODER_CHANNELS[-1], num_classes)
        self.wh_head = make_head(config.DECODER_CHANNELS[-1], 2)
        self.reg_head = make_head(config.DECODER_CHANNELS[-1], 2)

        self.hm_head[-1].bias.data.fill_(-2.19)

    def train(self, mode=True):
        super().train(mode)

        if self.freeze_encoder:
            self.encoder.eval()

        return self

    def forward(self, x):

        # ====================================================
        # 1. ResNet18 Backbone
        # ====================================================

        x = self.encoder[0](x)   # Stem Conv
        x = self.encoder[1](x)   # Stem BN
        x = self.encoder[2](x)   # Stem ReLU
        stem = x                 # 1/2, 64 channels

        x = self.encoder[3](x)   # MaxPool

        f1 = self.encoder[4](x)  # Layer1: 1/4, 64
        f2 = self.encoder[5](f1) # Layer2: 1/8, 128
        f3 = self.encoder[6](f2) # Layer3: 1/16, 256
        f4 = self.encoder[7](f3) # Layer4: 1/32, 512

        # ====================================================
        # 2. Decoder Stage 1
        # ====================================================

        p4_high = self.decoder(f4)

        # ====================================================
        # 3. TFFS P4
        # High: p4_high
        # Mid:  f3
        # Low:  downsample(f2)
        # ====================================================

        p4_low = self.down_p4(f2)

        p4 = self.fuse_p4(
            torch.cat(
                [p4_high, f3, p4_low],
                dim=1
            )
        )

        # ====================================================
        # 4. TFFS P3
        # High: upsample(p4)
        # Mid:  f2
        # Low:  downsample(f1)
        # ====================================================

        p3_high = self.upsample(p4)
        p3_low = self.down_p3(f1)

        p3 = self.fuse_p3(
            torch.cat(
                [p3_high, f2, p3_low],
                dim=1
            )
        )

        # ====================================================
        # 5. TFFS P2
        # High: upsample(p3)
        # Mid:  f1
        # Low:  downsample(stem)
        # ====================================================

        p2_high = self.upsample(p3)
        p2_low = self.down_p2(stem)

        feat = self.fuse_p2(
            torch.cat(
                [p2_high, f1, p2_low],
                dim=1
            )
        )

        # ====================================================
        # 6. CenterNet Detection Heads
        # ====================================================

        return {
            "hm": self.hm_head(feat),
            "wh": self.wh_head(feat),
            "reg": self.reg_head(feat)
        }
