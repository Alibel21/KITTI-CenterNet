import argparse
import csv
import json
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import config
from dataset import KittiDataset
from evaluate import evaluate, print_metrics
from losses import CenterNetLoss
from model_TFFS import CenterNet

FIELDS = ["epoch", "lr", "train_loss", "train_hm", "train_wh", "train_reg",
          "val_loss", "val_hm", "val_wh", "val_reg", "epoch_time_s",
          "AP", "AP50", "AP75", "APs", "APm", "APl"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="实验名，结果保存到 config.RUNS_DIR/<name>")
    p.add_argument("--pretrained", type=int, default=int(config.PRETRAINED), help="编码器是否加载预训练权重")
    p.add_argument("--freeze-encoder", type=int, default=int(config.FREEZE_ENCODER), help="是否冻结编码器")
    p.add_argument("--hm-loss", choices=["focal", "mse"], default=config.HM_LOSS)
    p.add_argument("--reg-loss", choices=["l1", "smooth_l1"], default=config.REG_LOSS)
    p.add_argument("--optimizer", choices=["adamw", "sgd"], default=config.OPTIMIZER)
    p.add_argument("--lr", type=float, default=config.LR)
    p.add_argument("--weight-decay", type=float, default=config.WEIGHT_DECAY, help="默认 AdamW 为 0.01，SGD 为 5e-4")
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--milestones", type=int, nargs="+", default=config.MILESTONES, help="学习率衰减为 0.1 倍的轮次")
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--workers", type=int, default=config.WORKERS)
    p.add_argument("--eval-every", type=int, default=config.EVAL_EVERY, help="每隔几轮计算一次验证集 mAP")
    p.add_argument("--log-every", type=int, default=config.LOG_EVERY, help="每隔多少次迭代打印一行训练进度")
    p.add_argument("--amp", type=int, default=int(config.AMP), help="训练时是否使用混合精度")
    p.add_argument("--seed", type=int, default=config.SEED)
    return p.parse_args()


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}


@torch.no_grad()
def validate(model, loader, criterion, device):
    """验证集损失：[total, hm, wh, reg] 的批平均。"""
    model.eval()
    total, n = 0, 0
    for batch in loader:
        batch = to_device(batch, device)
        total = total + criterion(model(batch["image"]), batch)[1]
        n += 1
    return (total / n).tolist()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")

    run_dir = config.RUNS_DIR / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2))

    train_set = KittiDataset("train", train=True)
    val_set = KittiDataset("val", train=False)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True,
                              num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)

    model = CenterNet(pretrained=bool(args.pretrained), freeze_encoder=bool(args.freeze_encoder)).to(device)
    criterion = CenterNetLoss(hm_loss=args.hm_loss, reg_loss=args.reg_loss)

    params = [p for p in model.parameters() if p.requires_grad]
    if args.optimizer == "adamw":
        wd = 0.01 if args.weight_decay is None else args.weight_decay
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=wd)
    else:
        wd = 5e-4 if args.weight_decay is None else args.weight_decay
        optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.milestones, gamma=config.GAMMA)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(args.amp))

    best_ap = -1.0
    with open(run_dir / "log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            lr = optimizer.param_groups[0]["lr"]
            model.train()
            t0 = time.time()
            total, n = 0, 0
            for it, batch in enumerate(train_loader, start=1):
                batch = to_device(batch, device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=bool(args.amp)):
                    out = model(batch["image"])
                loss, stats = criterion(out, batch)   # 损失在 float32 下计算
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total = total + stats
                n += 1
                if it % args.log_every == 0:
                    s = stats.tolist()
                    print(f"  epoch {epoch}/{args.epochs} iter {it}/{len(train_loader)} | "
                          f"loss {s[0]:.4f} (hm {s[1]:.4f} wh {s[2]:.4f} reg {s[3]:.4f}) | "
                          f"{time.time() - t0:.0f}s", flush=True)
            torch.cuda.synchronize()
            epoch_time = time.time() - t0
            scheduler.step()

            tr = (total / n).tolist()
            va = validate(model, val_loader, criterion, device)
            row = {"epoch": epoch, "lr": lr, "epoch_time_s": round(epoch_time, 1),
                   "train_loss": tr[0], "train_hm": tr[1], "train_wh": tr[2], "train_reg": tr[3],
                   "val_loss": va[0], "val_hm": va[1], "val_wh": va[2], "val_reg": va[3]}
            msg = (f"epoch {epoch}/{args.epochs} lr {lr:.2e} | train {tr[0]:.4f} | val {va[0]:.4f} "
                   f"| {epoch_time:.0f}s")

            if epoch % args.eval_every == 0 or epoch == args.epochs:
                m = evaluate(model, val_loader, device)
                row.update({k: m[k] for k in ["AP", "AP50", "AP75", "APs", "APm", "APl"]})
                msg += f" | val AP {m['AP']:.4f} AP50 {m['AP50']:.4f}"
                if m["AP"] > best_ap:
                    best_ap = m["AP"]
                    torch.save(model.state_dict(), run_dir / "best.pt")
                    msg += " *"
            writer.writerow(row)
            f.flush()
            print(msg, flush=True)

    torch.save(model.state_dict(), run_dir / "last.pt")

    # 用验证 AP 最高的权重，在验证集上完整评估一次，并保存预测记录供步骤 5 使用
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    metrics = evaluate(model, val_loader, device, save_dir=run_dir / "val_eval")
    print("\n最优权重在验证集上的结果：")
    print_metrics(metrics)


if __name__ == "__main__":
    main()
