"""Train the Dual-Stream SigLIP 2 model on CUB-200-2011 with Drive auto-resume."""

import csv
import math
import os
import random
import sys
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from config import BEST_MODEL, CHECKPOINT_LATEST, METRICS_CSV, Config
from data_cub import build_dataloaders, ensure_cub200, load_cub_class_names
from evaluate import compute_base_cache, run_evaluation
from model import DualStreamSigLIP2

METRIC_FIELDS = ["epoch", "train_loss", "train_acc", "test_loss", "test_top1", "test_top5",
                 "alpha", "scale", "lr_branch", "lr_alpha", "epoch_time_s"]


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def atomic_save(obj, path: str) -> None:
    """torch.save to ``<path>.tmp`` then os.replace, so a disconnect never corrupts ``path``."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_checkpoint(path: str):
    # Trusted, self-produced checkpoint (small tensors + optimizer/scheduler metadata).
    return torch.load(path, map_location="cpu", weights_only=False)


def init_metrics(path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=METRIC_FIELDS).writeheader()
    os.replace(tmp, path)


def truncate_metrics(path: str, last_epoch: int) -> None:
    """Drop rows from epochs that were never checkpointed (crash after logging, before saving)."""
    if not os.path.isfile(path):
        init_metrics(path)
        return
    with open(path, "r", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("epoch", "").strip().isdigit()
                and int(r["epoch"]) <= last_epoch]
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METRIC_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def append_metrics(path: str, row: dict) -> None:
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=METRIC_FIELDS).writerow(row)
        f.flush()
        os.fsync(f.fileno())


def fmt(x: float, nd: int = 4) -> str:
    return "" if x is None or x != x else f"{x:.{nd}f}"


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    cfg = Config()
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    if not use_cuda:
        print("[warn] CUDA not available - running on CPU (very slow, FP32).")

    os.makedirs(cfg.drive_save_dir, exist_ok=True)
    latest_path = os.path.join(cfg.drive_save_dir, CHECKPOINT_LATEST)
    best_path = os.path.join(cfg.drive_save_dir, BEST_MODEL)
    metrics_path = os.path.join(cfg.drive_save_dir, METRICS_CSV)

    # ---- Check for a resumable checkpoint before loading anything heavy ----
    ckpt = None
    start_epoch = 1
    if os.path.isfile(latest_path):
        ckpt = load_checkpoint(latest_path)
        start_epoch = int(ckpt["epoch"]) + 1
        print("=" * 64)
        print(f" RESUMING from {latest_path}")
        print(f" last completed epoch: {ckpt['epoch']} | best Top-1 so far: {ckpt['best_top1']:.2f}%")
        print("=" * 64)
        if start_epoch > cfg.epochs:
            print(f"[done] Training already finished ({ckpt['epoch']}/{cfg.epochs} epochs). "
                  f"Run evaluate.py for the final benchmark.")
            return

    # ---- Data ----
    ensure_cub200(cfg.data_dir)
    class_names = load_cub_class_names(cfg.data_dir)
    generator = torch.Generator()
    generator.manual_seed(cfg.seed)
    train_loader, test_loader = build_dataloaders(cfg, generator=generator, train=True)
    print(f"[data] train={len(train_loader.dataset)} test={len(test_loader.dataset)} "
          f"batch={cfg.batch_size} x accum={cfg.grad_accum_steps}")

    # ---- Model ----
    model = DualStreamSigLIP2(cfg.model_id, class_names, embed_dim=cfg.embed_dim, device=str(device))
    trainable_params = model.trainable_parameters()
    n_train = sum(p.numel() for p in trainable_params)
    n_frozen = sum(p.numel() for p in model.vision_model.parameters())
    print(f"[model] trainable={n_train:,} frozen={n_frozen:,}")

    optimizer = torch.optim.AdamW([
        {"params": list(model.spatial_branch.parameters()), "lr": cfg.lr_branch, "weight_decay": cfg.weight_decay},
        {"params": [model.alpha, model.log_scale], "lr": cfg.lr_alpha, "weight_decay": 0.0},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    # ---- Frozen test-feature cache (Branch A is frozen + test transform is deterministic) ----
    t_cache = time.time()
    test_cache = compute_base_cache(model, test_loader, device, desc="Caching frozen test features")
    print(f"[cache] frozen SigLIP 2 test features {tuple(test_cache[0].shape)} cached in "
          f"{time.time() - t_cache:.0f}s (reused for every evaluation)")

    # ---- Resume or fresh start ----
    if ckpt is not None:
        model.load_trainable_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if scheduler.T_max != cfg.epochs:
            print(f"[warn] cfg.epochs changed ({scheduler.T_max} -> {cfg.epochs}); updating cosine T_max.")
            scheduler.T_max = cfg.epochs
            # Re-anchor LRs on the closed-form cosine curve for the new horizon.
            for group, base_lr in zip(optimizer.param_groups, scheduler.base_lrs):
                group["lr"] = scheduler.eta_min + (base_lr - scheduler.eta_min) * (
                    1 + math.cos(math.pi * scheduler.last_epoch / cfg.epochs)) / 2
            scheduler._last_lr = [g["lr"] for g in optimizer.param_groups]
        scaler.load_state_dict(ckpt["scaler"])
        best_top1 = float(ckpt["best_top1"])
        if os.path.isfile(best_path):  # guard against a crash between best/latest saves
            best_top1 = max(best_top1, float(load_checkpoint(best_path).get("top1", -1.0)))
        truncate_metrics(metrics_path, last_epoch=int(ckpt["epoch"]))
        del ckpt
        print(f"[resume] continuing at epoch {start_epoch}/{cfg.epochs} | "
              f"alpha={model.alpha.item():.4f} scale={model.logit_scale().item():.2f}")
    else:
        best_top1 = -1.0
        init_metrics(metrics_path)
        print("[epoch 0] Baseline evaluation: frozen SigLIP 2 zero-shot (alpha = 0.0)")
        t0 = time.time()
        base = run_evaluation(model, test_loader, device, force_zero_alpha=True,
                              criterion=criterion, desc="Epoch 0 baseline", base_cache=test_cache)
        print(f"[epoch 0] test_loss={base['loss']:.4f} top1={base['top1']:.2f}% top5={base['top5']:.2f}% "
              f"({base['num_images']} images)")
        append_metrics(metrics_path, {
            "epoch": 0, "train_loss": "", "train_acc": "", "test_loss": fmt(base["loss"]),
            "test_top1": fmt(base["top1"]), "test_top5": fmt(base["top5"]), "alpha": fmt(0.0),
            "scale": fmt(model.logit_scale().item()), "lr_branch": "", "lr_alpha": "",
            "epoch_time_s": fmt(time.time() - t0, 1),
        })

    # ---- Training loop ----
    accum = max(1, cfg.grad_accum_steps)
    num_batches = len(train_loader)
    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.time()
        model.train()
        generator.manual_seed(cfg.seed + epoch)  # epoch-deterministic shuffling, resume-safe
        lr_branch = optimizer.param_groups[0]["lr"]
        lr_alpha = optimizer.param_groups[1]["lr"]
        if use_cuda:
            torch.cuda.reset_peak_memory_stats(device)

        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)  # accumulated on-GPU: no per-step host sync
        correct = torch.zeros((), device=device, dtype=torch.long)
        seen = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.epochs}", leave=False)
        for i, (images, labels) in enumerate(pbar):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            window = min(accum, num_batches - (i // accum) * accum)  # handles last partial window
            logits = model(images)  # FP32 logits (AMP handled inside the model)
            loss = criterion(logits, labels)
            scaler.scale(loss / window).backward()

            if (i + 1) % accum == 0 or (i + 1) == num_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            bs = labels.size(0)
            loss_sum += loss.detach() * bs
            correct += (logits.detach().argmax(dim=1) == labels).sum()
            seen += bs
            if (i + 1) % 25 == 0 or (i + 1) == num_batches:
                pbar.set_postfix(loss=f"{loss_sum.item() / seen:.4f}",
                                 acc=f"{100.0 * correct.item() / seen:.1f}",
                                 alpha=f"{model.alpha.item():.3f}")

        scheduler.step()
        train_loss = loss_sum.item() / seen
        train_acc = 100.0 * correct.item() / seen

        res = run_evaluation(model, test_loader, device, criterion=criterion, desc=f"Eval {epoch}",
                             base_cache=test_cache)
        epoch_time = time.time() - t0
        alpha_v = model.alpha.item()
        scale_v = model.logit_scale().item()
        peak = f" | peak VRAM {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GB" if use_cuda else ""
        print(f"[epoch {epoch}/{cfg.epochs}] train_loss={train_loss:.4f} train_acc={train_acc:.2f}% | "
              f"test_loss={res['loss']:.4f} top1={res['top1']:.2f}% top5={res['top5']:.2f}% | "
              f"alpha={alpha_v:.4f} scale={scale_v:.2f} | {epoch_time:.0f}s{peak}")

        # 1) best model (trainable state + text prototypes only)
        if res["top1"] > best_top1:
            best_top1 = res["top1"]
            atomic_save({
                "epoch": epoch,
                "model": model.get_trainable_state_dict(),
                "text_prototypes": model.text_prototypes.detach().cpu(),
                "class_names": class_names,
                "top1": res["top1"],
                "top5": res["top5"],
                "config": asdict(cfg),
            }, best_path)
            print(f"[best] new best Top-1 {best_top1:.2f}% -> {best_path}")

        # 2) metrics row (rows beyond the last checkpoint are dropped on resume)
        append_metrics(metrics_path, {
            "epoch": epoch, "train_loss": fmt(train_loss), "train_acc": fmt(train_acc),
            "test_loss": fmt(res["loss"]), "test_top1": fmt(res["top1"]), "test_top5": fmt(res["top5"]),
            "alpha": fmt(alpha_v), "scale": fmt(scale_v), "lr_branch": f"{lr_branch:.3e}",
            "lr_alpha": f"{lr_alpha:.3e}", "epoch_time_s": fmt(epoch_time, 1),
        })

        # 3) resumable training checkpoint (never includes frozen SigLIP 2 weights)
        atomic_save({
            "epoch": epoch,
            "model": model.get_trainable_state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_top1": best_top1,
            "config": asdict(cfg),
        }, latest_path)

    print(f"[done] Training complete. Best Top-1 = {best_top1:.2f}%. Run evaluate.py for the benchmark.")


if __name__ == "__main__":
    sys.exit(main())
