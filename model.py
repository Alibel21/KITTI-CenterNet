import torch
import torch.nn as nn
from torchvision.models import resnet18

import config

def make_head(in_channels, out_channels, mid_channels=config.HEAD_CHANNELS):
    """输出头：3×3 卷积 + ReLU + 1×1 卷积。"""
    return nn.Sequential(
        nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(mid_channels, out_channels, kernel_size=1),
    )


class CenterNet(nn.Module):
    def __init__(self, num_classes=config.NUM_CLASSES, pretrained=config.PRETRAINED, freeze_encoder=config.FREEZE_ENCODER):
        super().__init__()

        backbone = resnet18(weights=None)

        if pretrained:
            if not config.PRETRAINED_PATH.exists():
                raise FileNotFoundError(f"找不到预训练权重: {config.PRETRAINED_PATH}")
            backbone.load_state_dict(torch.load(config.PRETRAINED_PATH, map_location="cpu"))

        # 编码器：ResNet-18 去掉分类层，输出缩小 32 倍、512 通道的特征
        self.encoder = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
            backbone.layer1, 
            backbone.layer2, 
            backbone.layer3, 
            backbone.layer4,
        )

        self.freeze_encoder = freeze_encoder

        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

        # 解码器：三次（3×3 卷积 + 反卷积），每次放大 2 倍，512 -> 256 -> 128 -> 64 通道
        layers = []
        in_channels = 512
        for out_channels in [256, 128, 64]:
            layers += [
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(out_channels, out_channels, kernel_size=4, stride=2,
                                   padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ]
            in_channels = out_channels
        self.decoder = nn.Sequential(*layers)

        # 三个输出头
        self.hm_head = make_head(config.DECODER_CHANNELS[-1], num_classes)
        self.wh_head = make_head(config.DECODER_CHANNELS[-1], 2)
        self.reg_head = make_head(config.DECODER_CHANNELS[-1], 2)

        # 热力图初始输出接近 0（经 sigmoid 后约 0.1），避免训练初期正样本以外的位置损失过大
        self.hm_head[-1].bias.data.fill_(-2.19)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()  # 冻结时 BatchNorm 的统计量也不再更新
        return self

    def forward(self, x):
        feat = self.decoder(self.encoder(x))
        return {
            "hm": self.hm_head(feat),    # 热力图的 logits，未经 sigmoid
            "wh": self.wh_head(feat),
            "reg": self.reg_head(feat),
        }


if __name__ == "__main__":
    model = CenterNet()
    print("预训练权重已加载" if config.PRETRAINED and config.PRETRAINED_PATH.exists() else "未找到预训练权重，当前为随机初始化")
    out = model(torch.randn(2, 3, 384, 1280))
    for k, v in out.items():
        print(k, tuple(v.shape))
    print(f"参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
