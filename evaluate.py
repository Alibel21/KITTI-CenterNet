import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader
import config
from dataset import KittiDataset, read_labels
from model import CenterNet

# 类别名：若 ROOT/classes.txt 存在（每行一个，顺序同类别编号）则使用，否则用编号
_names_file = config.ROOT / "classes.txt"
if _names_file.exists():
    CLASS_NAMES = [s.strip() for s in _names_file.read_text().splitlines() if s.strip()]
else:
    CLASS_NAMES = [f"class_{i}" for i in range(config.NUM_CLASSES)]


@torch.no_grad()
def decode(out, K=100):
    """热力图 3×3 最大池化取峰值，取得分最高的 K 个；返回输入尺寸下的框 (B, K, 4)、得分 (B, K)、类别 (B, K)。"""
    hm = out["hm"].float().sigmoid()
    b, c, h, w = hm.shape
    peak = F.max_pool2d(hm, 3, stride=1, padding=1)
    hm = hm * (peak == hm).float()                 # 只保留 3×3 邻域内的局部最大值
    scores, inds = hm.reshape(b, -1).topk(K)
    cls = inds // (h * w)
    pix = inds % (h * w)
    ys = (pix // w).float()
    xs = (pix % w).float()
    idx = pix.unsqueeze(1).expand(-1, 2, -1)       # (B, 2, K)
    wh = out["wh"].float().reshape(b, 2, -1).gather(2, idx).clamp(min=0)
    reg = out["reg"].float().reshape(b, 2, -1).gather(2, idx)
    cx, cy = xs + reg[:, 0], ys + reg[:, 1]
    bw, bh = wh[:, 0], wh[:, 1]
    boxes = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dim=2) * config.STRIDE
    return boxes, scores, cls


def to_original(boxes, meta):
    """输入尺寸（letterbox 之后）下的框 -> 原图像素坐标。meta = [scale, pad_x, pad_y, w, h]。"""
    scale, pad_x, pad_y, w, h = [float(v) for v in meta]
    b = boxes.copy()
    b[:, [0, 2]] = ((b[:, [0, 2]] - pad_x) / scale).clip(0, w)
    b[:, [1, 3]] = ((b[:, [1, 3]] - pad_y) / scale).clip(0, h)
    return b


def _nan_to_none(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


@torch.no_grad()
def evaluate(model, loader, device, save_dir=None, K=100):
    """在 loader 上推理并用 pycocotools 评估。

    返回 AP（IoU 0.5:0.95）、AP50、AP75、APs/APm/APl 和分类别 AP。
    save_dir 不为空时保存 metrics.json、predictions.json（COCO 结果格式）、gt.json，供步骤 5 使用。
    """
    model.eval()
    images, anns, dets = [], [], []
    img_id, ann_id = 0, 1
    for batch in loader:
        out = model(batch["image"].to(device, non_blocking=True))
        boxes, scores, cls = decode(out, K)
        boxes, scores, cls = boxes.cpu().numpy(), scores.cpu().numpy(), cls.cpu().numpy()
        metas = batch["meta"].numpy()
        for i in range(boxes.shape[0]):
            img_id += 1
            w, h = float(metas[i][3]), float(metas[i][4])
            path = Path(batch["path"][i])
            images.append({"id": img_id, "file_name": str(path), "width": int(w), "height": int(h)})

            label_path = path.parents[2] / "labels" / path.parent.name / (path.stem + ".txt")
            gcls, gboxes = read_labels(label_path, w, h)
            for c, g in zip(gcls, gboxes):
                gw, gh = float(g[2] - g[0]), float(g[3] - g[1])
                anns.append({"id": ann_id, "image_id": img_id, "category_id": int(c) + 1,
                             "bbox": [float(g[0]), float(g[1]), gw, gh], "area": gw * gh, "iscrowd": 0})
                ann_id += 1

            b = to_original(boxes[i], metas[i])
            for j in range(b.shape[0]):
                pw, ph = float(b[j, 2] - b[j, 0]), float(b[j, 3] - b[j, 1])
                if pw <= 0 or ph <= 0:
                    continue
                dets.append({"image_id": img_id, "category_id": int(cls[i, j]) + 1,
                             "bbox": [float(b[j, 0]), float(b[j, 1]), pw, ph],
                             "score": float(scores[i, j])})

    categories = [{"id": k + 1, "name": CLASS_NAMES[k]} for k in range(config.NUM_CLASSES)]
    gt_dict = {"images": images, "annotations": anns, "categories": categories}
    n_gt = [sum(1 for a in anns if a["category_id"] == k + 1) for k in range(config.NUM_CLASSES)]

    keys = ["AP", "AP50", "AP75", "APs", "APm", "APl"]
    if not dets:
        metrics = {k: 0.0 for k in keys}
        metrics["per_class"] = [{"class": k, "name": CLASS_NAMES[k], "n_gt": n_gt[k], "AP50": None, "AP": None}
                                for k in range(config.NUM_CLASSES)]
    else:
        gt = COCO()
        gt.dataset = gt_dict
        with contextlib.redirect_stdout(io.StringIO()):
            gt.createIndex()
            dt = gt.loadRes(dets)
            ev = COCOeval(gt, dt, "bbox")
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        metrics = {k: float(v) for k, v in zip(keys, ev.stats[:6])}
        prec = ev.eval["precision"]  # (IoU 阈值, 召回点, 类别, 面积范围, maxDets)
        per_class = []
        for k in range(config.NUM_CLASSES):
            p = prec[:, :, k, 0, 2]            # 全部面积、maxDets=100
            p50 = prec[0, :, k, 0, 2]          # IoU=0.5
            per_class.append({
                "class": k, "name": CLASS_NAMES[k], "n_gt": n_gt[k],
                "AP50": _nan_to_none(p50[p50 > -1].mean()) if (p50 > -1).any() else None,
                "AP": _nan_to_none(p[p > -1].mean()) if (p > -1).any() else None,
            })
        metrics["per_class"] = per_class

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
        (save_dir / "predictions.json").write_text(json.dumps(dets))
        (save_dir / "gt.json").write_text(json.dumps(gt_dict))
    return metrics


def print_metrics(metrics):
    print("AP(0.5:0.95) {AP:.4f} | AP50 {AP50:.4f} | AP75 {AP75:.4f} | APs {APs:.4f} | APm {APm:.4f} | APl {APl:.4f}"
          .format(**metrics))
    print(f"{'类别':<14}{'GT 数':>8}{'AP50':>10}{'AP':>10}")
    for r in metrics["per_class"]:
        f = lambda v: "   -" if v is None else f"{v:.4f}"
        print(f"{r['name']:<14}{r['n_gt']:>8}{f(r['AP50']):>10}{f(r['AP']):>10}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="训练得到的 best.pt")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--workers", type=int, default=config.WORKERS)
    ap.add_argument("--out", default=None, help="结果保存目录，默认在权重所在目录下")
    args = ap.parse_args()

    device = torch.device("cuda")
    model = CenterNet(pretrained=False).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    loader = DataLoader(KittiDataset(args.split, train=False), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers)
    out_dir = args.out or Path(args.weights).parent / f"{args.split}_eval"
    metrics = evaluate(model, loader, device, save_dir=out_dir)
    print_metrics(metrics)
    print("结果已保存到", out_dir)
