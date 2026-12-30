#训练阶段的标注读取正确对应 YOLO 格式:
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

import config

ROOT = config.ROOT
IN_H, IN_W = config.IN_H, config.IN_W          # 模型输入尺寸
STRIDE = config.STRIDE                     # 输出特征图相对输入缩小的倍数
OUT_H, OUT_W = config.OUT_H,config.OUT_W   # 96, 320
NUM_CLASSES = config.NUM_CLASSES
MAX_OBJS = config.MAX_OBJS                  # 单张图最多处理的目标数
MEAN = np.array(config.MEAN, dtype=np.float32)
STD = np.array(config.STD, dtype=np.float32)


def gaussian_radius(h, w, min_overlap=0.7):
    """CenterNet 的高斯半径：中心点偏移该半径以内时，预测框与真值框的 IoU 仍不低于 min_overlap。"""
    a1, b1, c1 = 1, h + w, w * h * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(b1 ** 2 - 4 * a1 * c1)) / 2
    a2, b2, c2 = 4, 2 * (h + w), (1 - min_overlap) * w * h
    r2 = (b2 + math.sqrt(b2 ** 2 - 4 * a2 * c2)) / 2
    a3, b3, c3 = 4 * min_overlap, -2 * min_overlap * (h + w), (min_overlap - 1) * w * h
    r3 = (b3 + math.sqrt(b3 ** 2 - 4 * a3 * c3)) / 2
    return min(r1, r2, r3)


def draw_gaussian(heatmap, center, radius):
    """在 heatmap 上以 center 为中心画二维高斯，重叠处取较大值。"""
    diameter = 2 * radius + 1
    sigma = diameter / 6
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    gaussian = np.exp(-(x * x + y * y) / (2 * sigma * sigma))

    cx, cy = center
    h, w = heatmap.shape
    left, right = min(cx, radius), min(w - cx, radius + 1)
    top, bottom = min(cy, radius), min(h - cy, radius + 1)
    region = heatmap[cy - top:cy + bottom, cx - left:cx + right]
    patch = gaussian[radius - top:radius + bottom, radius - left:radius + right]
    np.maximum(region, patch, out=region)


def read_labels(label_path, img_w, img_h):
    """读取 YOLO 格式标注，返回类别数组和像素坐标 (x1, y1, x2, y2)。"""
    rows = [line.split() for line in label_path.read_text().splitlines() if line.strip()]
    if not rows:
        return np.zeros((0,), np.int64), np.zeros((0, 4), np.float32)
    data = np.array(rows, dtype=np.float32)
    classes = data[:, 0].astype(np.int64)
    cx, cy, w, h = data[:, 1] * img_w, data[:, 2] * img_h, data[:, 3] * img_w, data[:, 4] * img_h
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    return classes, boxes.astype(np.float32)


def letterbox(img, boxes):
    """等比缩放并居中填充到 (IN_H, IN_W)，框坐标同步换算。"""
    h, w = img.shape[:2]
    scale = min(IN_W / w, IN_H / h)
    new_w, new_h = round(w * scale), round(h * scale)
    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (IN_W - new_w) // 2, (IN_H - new_h) // 2
    canvas = np.full((IN_H, IN_W, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = img
    boxes = boxes * scale + np.array([pad_x, pad_y, pad_x, pad_y], dtype=np.float32)
    return canvas, boxes, scale, pad_x, pad_y


def make_targets(classes, boxes):
    """由输入尺寸下的框生成热力图、尺寸、偏移等训练目标。"""
    hm = np.zeros((NUM_CLASSES, OUT_H, OUT_W), dtype=np.float32)
    wh = np.zeros((MAX_OBJS, 2), dtype=np.float32)
    reg = np.zeros((MAX_OBJS, 2), dtype=np.float32)
    ind = np.zeros((MAX_OBJS,), dtype=np.int64)
    mask = np.zeros((MAX_OBJS,), dtype=np.float32)

    k = 0
    for cls, box in zip(classes, boxes):
        if k >= MAX_OBJS:
            break
        x1, y1, x2, y2 = box / STRIDE
        x1, x2 = np.clip([x1, x2], 0, OUT_W - 1)
        y1, y2 = np.clip([y1, y2], 0, OUT_H - 1)
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            continue
        center = np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float32)
        center_int = center.astype(np.int32)
        radius = max(0, int(gaussian_radius(math.ceil(h), math.ceil(w))))
        draw_gaussian(hm[cls], center_int, radius)
        wh[k] = (w, h)
        reg[k] = center - center_int
        ind[k] = center_int[1] * OUT_W + center_int[0]
        mask[k] = 1
        k += 1
    return hm, wh, reg, ind, mask


class KittiDataset(Dataset):
    def __init__(self, split, train=False):
        """split 为 "train"、"val" 或 "test"；train=True 时随机水平翻转。"""
        self.paths = [Path(p) for p in (config.SPLIT_DIR / f"{split}.txt").read_text().split()]
        self.train = train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        label_path = path.parents[2] / "labels" / path.parent.name / (path.stem + ".txt")

        img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        classes, boxes = read_labels(label_path, w, h)
        img, boxes, scale, pad_x, pad_y = letterbox(img, boxes)

        if self.train and np.random.rand() < 0.5:
            img = img[:, ::-1]
            boxes = np.stack([IN_W - boxes[:, 2], boxes[:, 1], IN_W - boxes[:, 0], boxes[:, 3]], axis=1)

        img = (img.astype(np.float32) / 255.0 - MEAN) / STD
        img = np.ascontiguousarray(img.transpose(2, 0, 1))
        hm, wh, reg, ind, mask = make_targets(classes, boxes)

        return {
            "image": torch.from_numpy(img),
            "hm": torch.from_numpy(hm),
            "wh": torch.from_numpy(wh),
            "reg": torch.from_numpy(reg),
            "ind": torch.from_numpy(ind),
            "mask": torch.from_numpy(mask),
            "meta": torch.tensor([scale, pad_x, pad_y, w, h], dtype=torch.float32),
            "path": str(path),
        }


def targets_to_boxes(sample):
    """由 ind、reg、wh 还原输入尺寸下的框 (x1, y1, x2, y2)，用于检查。"""
    boxes = []
    for i in range(int(sample["mask"].sum())):
        idx = int(sample["ind"][i])
        cx = (idx % OUT_W + float(sample["reg"][i][0])) * STRIDE
        cy = (idx // OUT_W + float(sample["reg"][i][1])) * STRIDE
        w, h = float(sample["wh"][i][0]) * STRIDE, float(sample["wh"][i][1]) * STRIDE
        boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    return boxes


def save_check_image(sample, out_path):
    """上半：还原的框画在输入图上；下半：各类别热力图取最大值叠加。"""
    img = sample["image"].numpy().transpose(1, 2, 0) * STD + MEAN
    img = cv2.cvtColor((img * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    top = img.copy()
    for x1, y1, x2, y2 in targets_to_boxes(sample):
        cv2.rectangle(top, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 1)
    heat = sample["hm"].numpy().max(axis=0)
    heat = cv2.resize(heat, (IN_W, IN_H), interpolation=cv2.INTER_NEAREST)
    color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    bottom = cv2.addWeighted(img, 0.5, color, 0.5, 0)
    cv2.imwrite(str(out_path), np.vstack([top, bottom]))


if __name__ == "__main__":
    # 自检：形状、热力图峰值、还原的框，并保存检查图片
    ds = KittiDataset("train", train=True)
    sample = ds[0]
    for key in ["image", "hm", "wh", "reg", "ind", "mask", "meta"]:
        print(key, tuple(sample[key].shape))
    print("目标数:", int(sample["mask"].sum()), " 热力图峰值=1 的位置数:", int((sample["hm"] == 1).sum()))

    max_objs, bad = 0, 0
    for i in range(0, len(ds), 30):
        s = ds[i]
        n = int(s["mask"].sum())
        max_objs = max(max_objs, n)
        peaks = int((s["hm"] == 1).sum())
        if peaks != n:
            bad += 1
    print(f"抽查 {len(range(0, len(ds), 30))} 张：单图最多目标数 {max_objs}，峰值数与目标数不一致的图 {bad} 张")

    out_dir = ROOT / "check"
    out_dir.mkdir(exist_ok=True)
    save_check_image(KittiDataset("train", train=False)[0], out_dir / "check_0.png")
    save_check_image(KittiDataset("train", train=False)[100], out_dir / "check_100.png")
    print("检查图片已保存到", out_dir)
