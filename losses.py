import torch
import torch.nn as nn
import torch.nn.functional as F

import config

def focal_loss(logits, gt):
    """CenterNet 的惩罚衰减 Focal Loss。

    logits: (B, C, H, W) 热力图 logits；gt: 同形状的高斯热力图标签，中心点处恰为 1。
    正样本（gt == 1）：-(1-p)^2 * log(p)
    负样本（gt < 1）：-(1-gt)^4 * p^2 * log(1-p)，离中心越近，(1-gt)^4 越小，惩罚越轻。
    总和除以正样本数。
    """
    logits = logits.float()
    pred = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    log_pred = F.logsigmoid(logits)        # log(p)，数值稳定
    log_one_minus = F.logsigmoid(-logits)  # log(1-p)，数值稳定
    pos = gt.eq(1).float()
    neg = 1.0 - pos
    pos_loss = (log_pred * (1 - pred) ** 2 * pos).sum()
    neg_loss = (log_one_minus * pred ** 2 * (1 - gt) ** 4 * neg).sum()
    return -(pos_loss + neg_loss) / pos.sum().clamp(min=1)


def mse_heatmap_loss(logits, gt):
    """热力图 MSE 对比实验用：sigmoid 后与高斯标签逐位置求平方差，总和除以正样本数（与 Focal 同一尺度）。"""
    pred = torch.sigmoid(logits.float())
    return ((pred - gt) ** 2).sum() / gt.eq(1).sum().clamp(min=1)


def gather_feat(feat, ind):
    """feat: (B, C, H, W)，ind: (B, K) 展平后的位置索引 -> (B, K, C)，取出目标中心处的特征。"""
    b, c, h, w = feat.shape
    feat = feat.flatten(2).permute(0, 2, 1)  # (B, H*W, C)
    return feat.gather(1, ind.unsqueeze(2).expand(-1, -1, c))


def masked_reg_loss(pred, target, ind, mask, kind="l1"):
    """只在目标中心处计算回归损失，mask 为 0 的填充位置不参与；按有效坐标数取平均。"""
    pred = gather_feat(pred.float(), ind)
    m = mask.unsqueeze(2).expand_as(pred)
    if kind == "l1":
        loss = F.l1_loss(pred * m, target * m, reduction="sum")
    else:
        loss = F.smooth_l1_loss(pred * m, target * m, reduction="sum")
    return loss / (m.sum() + 1e-4)


class CenterNetLoss(nn.Module):
    """总损失 = 热力图损失 + 0.1 * 尺寸损失 + 1.0 * 偏移损失（权重同原版 CenterNet）。"""

    def __init__(self, hm_loss="focal", reg_loss="l1", wh_weight=config.WH_WEIGHT, reg_weight=config.REG_WEIGHT):
        super().__init__()
        self.hm_loss = hm_loss
        self.reg_loss = reg_loss
        self.wh_weight = wh_weight
        self.reg_weight = reg_weight

    def forward(self, out, batch):
        hm_fn = focal_loss if self.hm_loss == "focal" else mse_heatmap_loss
        hm = hm_fn(out["hm"], batch["hm"])
        wh = masked_reg_loss(out["wh"], batch["wh"], batch["ind"], batch["mask"], self.reg_loss)
        reg = masked_reg_loss(out["reg"], batch["reg"], batch["ind"], batch["mask"], self.reg_loss)
        total = hm + self.wh_weight * wh + self.reg_weight * reg
        return total, torch.stack([total, hm, wh, reg]).detach()
