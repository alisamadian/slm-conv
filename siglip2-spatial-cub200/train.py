"""Train the Dual-Stream SigLIP 2 model with held-out unsmoothed val_loss selection & Drive auto-resume."""

import csv
import math
import os
import random
import sys
import time
from dataclasses import asdict, replace
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from config import (
    ARCH_VERSION,
    BEST_MODEL,
    CHECKPOINT_LATEST,
    EVAL_SUMMARY,
    LAST_MODEL,
    METRICS_CSV,
    Config,
    dataset_display_name,
)
from data_cub import build_dataloader, check_no_leakage, ensure_dataset, load_class_names
from evaluate import compute_vision_cache, run_evaluation
from model import DualStreamSigLIP2

METRIC_FIELDS = [
    "epoch", "train_loss", "train_acc",
    "val_loss", "val_top1", "val_top5",
    "alpha", "scale", "lr_branch", "lr_alpha", "epoch_time_s", "layer_weights", "peak_vram_gb",
]

# Every architectural, fusion, data-split, and hyperparameter switch (excluding auto-detected embed_dim).
STRUCTURAL_KEYS = (
    "dataset",
    "model_id",
    "image_size",
    "branch_width",
    "token_dropout",
    "spatial_token_drop",
    "branch_dropout",
    "multilayer_fusion",
    "num_fusion_layers",
    "use_coordconv",
    "use_cbam",
    "pyramid_scales",
    "fusion_mode",
    "alpha_init",
    "canonical_class_names",
    "learn_prototypes",
    "val_fraction",
    "split_seed",
    "batch_size",
    "grad_accum_steps",
    "epochs",
    "lr_branch",
    "lr_alpha",
    "lr_proto",
    "weight_decay",
    "label_smoothing",
    "seed",
)

LEGACY_STRUCTURAL_DEFAULTS = {
    "canonical_class_names": False,
    "num_fusion_layers": 3,
    "spatial_token_drop": False,
    "use_coordconv": True,
    "use_cbam": True,
    "pyramid_scales": 2,
    "fusion_mode": "scalar",
    "alpha_init": 0.05,
    "lr_proto": 1e-4,
}


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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


def is_checkpoint_compatible(meta: dict, cfg: Config) -> Tuple[bool, str]:
    """Return ``(compatible, reason)`` checking arch_version and all structural/HP switches."""
    ckpt_ver = meta.get("arch_version")
    if ckpt_ver != ARCH_VERSION:
        return False, f"arch_version={ckpt_ver!r} -> {ARCH_VERSION!r}"
    saved_cfg = meta.get("config", {})
    for key in STRUCTURAL_KEYS:
        old_val = saved_cfg.get(key, LEGACY_STRUCTURAL_DEFAULTS.get(key))
        new_val = getattr(cfg, key)
        if old_val != new_val:
            return False, f"{key}={old_val!r} -> {new_val!r}"
    return True, "compatible"


def archive_incompatible_run_if_needed(drive_save_dir: str, cfg: Config) -> None:
    """Safely archive incompatible checkpoints (older arch or changed toggles) before starting fresh."""
    probe = os.path.join(drive_save_dir, CHECKPOINT_LATEST)
    if not os.path.isfile(probe):
        probe = os.path.join(drive_save_dir, BEST_MODEL)
    if not os.path.isfile(probe):
        return

    meta = load_checkpoint(probe)
    ok, reason = is_checkpoint_compatible(meta, cfg)
    if ok:
        return

    k = 1
    while os.path.exists(os.path.join(drive_save_dir, f"archived_run_{k}")):
        k += 1
    archive_dir = os.path.join(drive_save_dir, f"archived_run_{k}")
    os.makedirs(archive_dir, exist_ok=True)

    moved = []
    for fname in (CHECKPOINT_LATEST, BEST_MODEL, LAST_MODEL, METRICS_CSV, EVAL_SUMMARY):
        src = os.path.join(drive_save_dir, fname)
        if os.path.isfile(src):
            os.replace(src, os.path.join(archive_dir, fname))
            moved.append(fname)

    print("=" * 68)
    print(f" [archived] Existing run differs ({reason}).")
    print(f" Moved {moved} -> {archive_dir}")
    print(f" Starting a clean {ARCH_VERSION} run.")
    print("=" * 68)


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


def fmt_layers(model: DualStreamSigLIP2) -> str:
    lw = model.layer_weights()
    return "|".join(f"{w:.4f}" for w in lw) if lw is not None else ""


def _model_payload(epoch: int, model: DualStreamSigLIP2, class_names,
                   val_res: dict, cfg_dict: dict, peak_vram_gb: float) -> dict:
    return {
        "arch_version": ARCH_VERSION,
        "epoch": epoch,
        "model": model.get_trainable_state_dict(),
        "text_prototypes": model.text_prototypes.detach().cpu(),
        "class_names": class_names,
        "val_top1": val_res["top1"],
        "val_top5": val_res["top5"],
        "val_loss": val_res["loss"],
        "peak_vram_gb": peak_vram_gb,
        "config": cfg_dict,
    }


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
    archive_incompatible_run_if_needed(cfg.drive_save_dir, cfg)

    latest_path = os.path.join(cfg.drive_save_dir, CHECKPOINT_LATEST)
    best_path = os.path.join(cfg.drive_save_dir, BEST_MODEL)
    last_path = os.path.join(cfg.drive_save_dir, LAST_MODEL)
    metrics_path = os.path.join(cfg.drive_save_dir, METRICS_CSV)

    # ---- Check for a resumable checkpoint before loading anything heavy ----
    ckpt = None
    start_epoch = 1
    if os.path.isfile(latest_path):
        ckpt = load_checkpoint(latest_path)
        start_epoch = int(ckpt["epoch"]) + 1
        print("=" * 68)
        print(f" RESUMING from {latest_path} ({ARCH_VERSION})")
        print(f" last completed epoch: {ckpt['epoch']} | "
              f"best val_loss: {ckpt['best_val_loss']:.4f} (val Top-1: {ckpt['best_val_top1']:.2f}%)")
        print("=" * 68)
        if start_epoch > cfg.epochs:
            print(f"[done] Training already finished ({ckpt['epoch']}/{cfg.epochs} epochs). "
                  f"Run evaluate.py for the untouched official test benchmark.")
            return

    # ---- Data (train + held-out val ONLY; official test is never loaded here) ----
    ensure_dataset(cfg)
    n_tr, n_va, n_te = check_no_leakage(cfg)
    class_names = load_class_names(cfg.data_dir, dataset=cfg.dataset, canonical=cfg.canonical_class_names)
    generator = torch.Generator()
    generator.manual_seed(cfg.seed)
    train_loader = build_dataloader(cfg, split="train", generator=generator)
    val_loader = build_dataloader(cfg, split="val")
    print(f"[data] {dataset_display_name(cfg.dataset)} split verified (0 overlap): train={n_tr} val={n_va} "
          f"(test={n_te} held out for evaluate.py) | img={cfg.image_size} | batch={cfg.batch_size} x accum={cfg.grad_accum_steps} "
          f"| canonical_names={cfg.canonical_class_names}")

    # ---- Model ----
    model = DualStreamSigLIP2(
        cfg.model_id, class_names, embed_dim=cfg.embed_dim, device=str(device),
        branch_width=cfg.branch_width, token_dropout=cfg.token_dropout,
        spatial_token_drop=cfg.spatial_token_drop,
        branch_dropout=cfg.branch_dropout, multilayer_fusion=cfg.multilayer_fusion,
        num_fusion_layers=cfg.num_fusion_layers,
        use_coordconv=cfg.use_coordconv, use_cbam=cfg.use_cbam,
        pyramid_scales=cfg.pyramid_scales, fusion_mode=cfg.fusion_mode,
        alpha_init=cfg.alpha_init, learn_prototypes=cfg.learn_prototypes,
        dataset=cfg.dataset,
    )
    cfg_dict = asdict(replace(cfg, embed_dim=model.embed_dim))

    trainable_params = model.trainable_parameters()
    n_train = sum(p.numel() for p in trainable_params)
    n_frozen = sum(p.numel() for p in model.frozen_parameters())
    print(f"[model] {ARCH_VERSION} | trainable={n_train:,} frozen={n_frozen:,} "
          f"({100.0 * n_train / (n_train + n_frozen):.2f}% trainable) | "
          f"fusion={cfg.fusion_mode}(alpha0={cfg.alpha_init:g}) | "
          f"coordconv={cfg.use_coordconv} cbam={cfg.use_cbam} scales={cfg.pyramid_scales} patch_drop={cfg.spatial_token_drop} | "
          f"width={cfg.branch_width} lr={cfg.lr_branch:.1e} wd={cfg.weight_decay:g} "
          f"drop={cfg.token_dropout:g}/{cfg.branch_dropout:g} | proto={cfg.learn_prototypes} | seed={cfg.seed}")
    print(f"[loss] train label_smoothing={cfg.label_smoothing:g} | val_loss label_smoothing=0.0 (unsmoothed true NLL)")

    param_groups = [
        {"params": model.branch_parameters(), "lr": cfg.lr_branch, "weight_decay": cfg.weight_decay},
        {"params": model.gate_parameters(), "lr": cfg.lr_alpha, "weight_decay": 0.0},
    ]
    if model.proto_delta is not None:
        param_groups.append({"params": [model.proto_delta], "lr": cfg.lr_proto, "weight_decay": cfg.weight_decay})
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-6)
    train_criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    val_criterion = nn.CrossEntropyLoss(label_smoothing=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    # ---- Frozen validation feature cache ----
    t_cache = time.time()
    val_cache = compute_vision_cache(model, val_loader, device, desc="Caching frozen val features")
    grid_dev = val_cache[1].device.type
    grid_gib = val_cache[1].numel() * val_cache[1].element_size() / (1024 ** 3)
    print(f"[cache] frozen SigLIP 2 val features v_base={tuple(val_cache[0].shape)} "
          f"patches={tuple(val_cache[1].shape)} ({grid_gib:.2f} GiB on {grid_dev}) cached in {time.time() - t_cache:.1f}s")

    # ---- Resume or fresh start ----
    max_peak_vram_gb = 0.0
    if ckpt is not None:
        model.load_trainable_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if scheduler.T_max != cfg.epochs:
            print(f"[warn] cfg.epochs changed ({scheduler.T_max} -> {cfg.epochs}); updating cosine T_max.")
            scheduler.T_max = cfg.epochs
            for group, base_lr in zip(optimizer.param_groups, scheduler.base_lrs):
                group["lr"] = scheduler.eta_min + (base_lr - scheduler.eta_min) * (
                    1 + math.cos(math.pi * scheduler.last_epoch / cfg.epochs)) / 2
            scheduler._last_lr = [g["lr"] for g in optimizer.param_groups]
        scaler.load_state_dict(ckpt["scaler"])
        best_val_top1 = float(ckpt["best_val_top1"])
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        max_peak_vram_gb = float(ckpt.get("peak_vram_gb", 0.0))
        if os.path.isfile(best_path):  # guard against a crash between best/latest saves
            best_meta = load_checkpoint(best_path)
            b_top1 = float(best_meta.get("val_top1", -1.0))
            b_loss = float(best_meta.get("val_loss", float("inf")))
            if b_loss < best_val_loss or (b_loss == best_val_loss and b_top1 > best_val_top1):
                best_val_loss, best_val_top1 = b_loss, b_top1
        truncate_metrics(metrics_path, last_epoch=int(ckpt["epoch"]))
        del ckpt
        print(f"[resume] continuing at epoch {start_epoch}/{cfg.epochs} | "
              f"alpha={model.alpha_summary():.4f} scale={model.logit_scale().item():.2f}")
    else:
        best_val_top1 = -1.0
        best_val_loss = float("inf")
        init_metrics(metrics_path)
        print("[epoch 0] Baseline evaluation on held-out val split: frozen SigLIP 2 zero-shot (alpha = 0.0)")
        t0 = time.time()
        base = run_evaluation(model, val_loader, device, force_zero_alpha=True,
                              criterion=val_criterion, desc="Epoch 0 val baseline", vision_cache=val_cache)
        print(f"[epoch 0] val_loss={base['loss']:.4f} val_top1={base['top1']:.2f}% "
              f"val_top5={base['top5']:.2f}% ({base['num_images']} val images)")
        append_metrics(metrics_path, {
            "epoch": 0, "train_loss": "", "train_acc": "", "val_loss": fmt(base["loss"]),
            "val_top1": fmt(base["top1"]), "val_top5": fmt(base["top5"]), "alpha": fmt(0.0),
            "scale": fmt(model.logit_scale().item()), "lr_branch": "", "lr_alpha": "",
            "epoch_time_s": fmt(time.time() - t0, 1), "layer_weights": fmt_layers(model),
            "peak_vram_gb": "",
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
            loss = train_criterion(logits, labels)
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
                                 alpha=f"{model.alpha_summary():.3f}")

        scheduler.step()
        train_loss = loss_sum.item() / seen
        train_acc = 100.0 * correct.item() / seen

        val_res = run_evaluation(model, val_loader, device, criterion=val_criterion,
                                 desc=f"Val {epoch}", vision_cache=val_cache)
        epoch_time = time.time() - t0
        alpha_v = model.alpha_summary()
        scale_v = model.logit_scale().item()
        lw = model.layer_weights()
        lw_note = f" w={[round(w, 3) for w in lw]}" if lw is not None else ""
        epoch_peak_gb = torch.cuda.max_memory_allocated(device) / (2 ** 30) if use_cuda else 0.0
        max_peak_vram_gb = max(max_peak_vram_gb, epoch_peak_gb)
        peak = f" | peak VRAM {epoch_peak_gb:.2f} GB" if use_cuda else ""
        print(f"[epoch {epoch}/{cfg.epochs}] train_loss={train_loss:.4f} train_acc={train_acc:.2f}% | "
              f"val_loss={val_res['loss']:.4f} val_top1={val_res['top1']:.2f}% val_top5={val_res['top5']:.2f}% | "
              f"alpha={alpha_v:.4f} scale={scale_v:.2f}{lw_note} | {epoch_time:.0f}s{peak}")

        # 1) best model selected strictly on lowest unsmoothed validation NLL (tie-break: higher val Top-1)
        improved = (val_res["loss"] < best_val_loss) or (
            val_res["loss"] == best_val_loss and val_res["top1"] > best_val_top1
        )
        if improved:
            best_val_loss = val_res["loss"]
            best_val_top1 = val_res["top1"]
            atomic_save(_model_payload(epoch, model, class_names, val_res, cfg_dict, max_peak_vram_gb), best_path)
            print(f"[best] new lowest val_loss {best_val_loss:.4f} (val Top-1 {best_val_top1:.2f}%) -> {best_path}")

        # 2) final-epoch model snapshot (so evaluate.py reports both best-val and final-epoch test accuracy)
        if epoch == cfg.epochs:
            atomic_save(_model_payload(epoch, model, class_names, val_res, cfg_dict, max_peak_vram_gb), last_path)

        # 3) metrics row (rows beyond the last checkpoint are dropped on resume)
        append_metrics(metrics_path, {
            "epoch": epoch, "train_loss": fmt(train_loss), "train_acc": fmt(train_acc),
            "val_loss": fmt(val_res["loss"]), "val_top1": fmt(val_res["top1"]), "val_top5": fmt(val_res["top5"]),
            "alpha": fmt(alpha_v), "scale": fmt(scale_v), "lr_branch": f"{lr_branch:.3e}",
            "lr_alpha": f"{lr_alpha:.3e}", "epoch_time_s": fmt(epoch_time, 1),
            "layer_weights": fmt_layers(model), "peak_vram_gb": fmt(epoch_peak_gb, 2) if use_cuda else "",
        })

        # 4) resumable training checkpoint (never includes frozen SigLIP 2 weights)
        atomic_save({
            "arch_version": ARCH_VERSION,
            "epoch": epoch,
            "model": model.get_trainable_state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_val_top1": best_val_top1,
            "best_val_loss": best_val_loss,
            "peak_vram_gb": max_peak_vram_gb,
            "config": cfg_dict,
        }, latest_path)

    vram_done = f" | Peak VRAM = {max_peak_vram_gb:.2f} GB" if use_cuda else ""
    print(f"[done] Training complete ({dataset_display_name(cfg.dataset)}). "
          f"Best val_loss = {best_val_loss:.4f} (val Top-1 = {best_val_top1:.2f}%){vram_done}. "
          f"Run evaluate.py for the official {n_te:,}-image test benchmark.")


if __name__ == "__main__":
    sys.exit(main())
