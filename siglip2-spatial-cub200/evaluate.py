"""Benchmark frozen SigLIP 2 baseline vs. trained Dual-Stream checkpoints on the official test split."""

import math
import os
import time
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from tqdm.auto import tqdm

from config import ARCH_VERSION, BEST_MODEL, EVAL_SUMMARY, LAST_MODEL, Config, dataset_display_name
from data_cub import build_dataloader, check_no_leakage, ensure_dataset, load_class_names

# (v_base (N, D) FP32 on device, patch_grids (N, [K,] C, H, W) on GPU or CPU, labels (N,) on device)
VisionCache = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@torch.no_grad()
def compute_vision_cache(model, loader, device: torch.device,
                         desc: str = "Caching frozen vision features") -> VisionCache:
    """Run frozen SigLIP 2 once over a *non-shuffled, deterministic* loader (e.g. val split).

    Pre-allocates storage directly on the target device (GPU whenever >= 4.5 GiB of usable VRAM
    headroom remains after flushing PyTorch's caching pool, else CPU) to avoid a ``torch.cat``
    double-memory spike.
    """
    model.eval()
    n_total = len(loader.dataset)
    v_base_all = None
    grid_all = None
    labels_all = None
    offset = 0

    for images, y in tqdm(loader, desc=desc, leave=False):
        vb, pg = model.encode_vision(images.to(device, non_blocking=True))
        bs = vb.size(0)

        if grid_all is None:
            v_base_all = torch.empty((n_total, vb.size(1)), dtype=vb.dtype, device=device)
            labels_all = torch.empty((n_total,), dtype=y.dtype, device=device)
            grid_dev = torch.device("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()
                free_bytes, _ = torch.cuda.mem_get_info(device)
                pool_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
                usable_bytes = free_bytes + pool_free
                total_grid_bytes = n_total * pg[0].numel() * pg.element_size()
                if usable_bytes - total_grid_bytes >= int(3.5 * (1024 ** 3)):
                    grid_dev = device
            grid_all = torch.empty((n_total, *pg.shape[1:]), dtype=pg.dtype, device=grid_dev)

        end = offset + bs
        v_base_all[offset:end].copy_(vb, non_blocking=True)
        grid_all[offset:end].copy_(pg, non_blocking=True)
        labels_all[offset:end].copy_(y.to(device, non_blocking=True), non_blocking=True)
        offset = end

    if grid_all is None:
        raise RuntimeError("compute_vision_cache received an empty loader")
    return v_base_all[:offset], grid_all[:offset], labels_all[:offset]


@torch.no_grad()
def run_evaluation(model, loader, device: torch.device, force_zero_alpha: bool = False,
                   criterion: Optional[nn.Module] = None, measure_latency: bool = False,
                   desc: str = "eval", vision_cache: Optional[VisionCache] = None) -> Dict[str, float]:
    """Top-1 / Top-5 accuracy (%) over the whole split, optional loss and GPU latency."""
    if vision_cache is not None and measure_latency:
        raise ValueError("Cannot combine vision_cache with measure_latency (latency would exclude Branch A)")

    model.eval()
    use_cuda = device.type == "cuda"
    correct1 = correct5 = total = 0
    loss_sum = 0.0
    fwd_time = 0.0

    def accumulate(logits: torch.Tensor, labels: torch.Tensor) -> None:
        nonlocal correct1, correct5, total, loss_sum
        if criterion is not None:
            loss_sum += criterion(logits, labels).item() * labels.size(0)
        top5 = logits.topk(min(5, logits.size(1)), dim=1).indices
        hits = top5.eq(labels.unsqueeze(1))
        correct1 += hits[:, 0].sum().item()
        correct5 += hits.any(dim=1).sum().item()
        total += labels.size(0)

    if vision_cache is not None:
        v_bases, patch_grids, all_labels = vision_cache
        batch_size = getattr(loader, "batch_size", 64) or 64
        for s in range(0, v_bases.size(0), batch_size):
            e = s + batch_size
            vb = v_bases[s:e].to(device, non_blocking=True)
            yb = all_labels[s:e].to(device, non_blocking=True)
            pg = None if force_zero_alpha else patch_grids[s:e].to(device, non_blocking=True)
            logits = model.forward_from_vision(vb, pg, force_zero_alpha=force_zero_alpha)
            accumulate(logits, yb)
    else:
        for images, labels in tqdm(loader, desc=desc, leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if measure_latency and use_cuda:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            logits = model(images, force_zero_alpha=force_zero_alpha)
            if measure_latency and use_cuda:
                torch.cuda.synchronize(device)
            fwd_time += time.perf_counter() - t0
            accumulate(logits, labels)

    return {
        "top1": 100.0 * correct1 / total,
        "top5": 100.0 * correct5 / total,
        "loss": loss_sum / total if criterion is not None else float("nan"),
        "ms_per_image": 1000.0 * fwd_time / total,
        "num_images": total,
    }


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _score_hits(logits: torch.Tensor, labels: torch.Tensor) -> Tuple[int, int]:
    top5 = logits.topk(min(5, logits.size(1)), dim=1).indices
    hits = top5.eq(labels.unsqueeze(1))
    return hits[:, 0].sum().item(), hits.any(dim=1).sum().item()


@torch.no_grad()
def _benchmark_test_set(model, last_ckpt: Optional[dict], test_loader, device: torch.device,
                        image_size: int) -> Dict[str, Dict[str, float]]:
    """Single-pass test benchmark: runs frozen Branch A once per batch and scores all heads."""
    model.eval()
    forward_last = model.build_inference_head(last_ckpt["model"]) if last_ckpt is not None else None

    # Warm-up so CUDA init / kernel selection is not counted in latency.
    warm = torch.randn(2, 3, image_size, image_size, device=device)
    vb_w, pg_w = model.encode_vision(warm)
    model.forward_from_vision(vb_w, None, force_zero_alpha=True)
    model.forward_from_vision(vb_w, pg_w, force_zero_alpha=False)
    if forward_last is not None:
        forward_last(vb_w, pg_w)
    _sync(device)

    stats = {
        "base": [0, 0, 0.0],
        "best": [0, 0, 0.0],
    }
    if forward_last is not None:
        stats["last"] = [0, 0, 0.0]
    total = 0

    for images, labels in tqdm(test_loader, desc="Evaluating official test split", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        _sync(device)
        t0 = time.perf_counter()
        v_base, patch_grid = model.encode_vision(images)
        _sync(device)
        dt_vision = time.perf_counter() - t0

        t0 = time.perf_counter()
        logits_base = model.forward_from_vision(v_base, None, force_zero_alpha=True)
        _sync(device)
        dt_base = time.perf_counter() - t0

        t0 = time.perf_counter()
        logits_best = model.forward_from_vision(v_base, patch_grid, force_zero_alpha=False)
        _sync(device)
        dt_best = time.perf_counter() - t0

        c1, c5 = _score_hits(logits_base, labels)
        stats["base"][0] += c1
        stats["base"][1] += c5
        stats["base"][2] += dt_vision + dt_base

        c1, c5 = _score_hits(logits_best, labels)
        stats["best"][0] += c1
        stats["best"][1] += c5
        stats["best"][2] += dt_vision + dt_best

        if forward_last is not None:
            t0 = time.perf_counter()
            logits_last = forward_last(v_base, patch_grid)
            _sync(device)
            dt_last = time.perf_counter() - t0
            c1, c5 = _score_hits(logits_last, labels)
            stats["last"][0] += c1
            stats["last"][1] += c5
            stats["last"][2] += dt_vision + dt_last

        total += labels.size(0)

    out = {}
    for k, (c1, c5, sec) in stats.items():
        out[k] = {
            "top1": 100.0 * c1 / total,
            "top5": 100.0 * c5 / total,
            "ms_per_image": 1000.0 * sec / total,
            "num_images": total,
        }
    return out


def _atomic_write_text(text: str, path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _configs_match_for_pair(best_cfg: dict, last_cfg: dict) -> bool:
    defaults = {"num_fusion_layers": 3, "spatial_token_drop": False}
    keys = (
        "dataset", "model_id", "image_size", "branch_width", "multilayer_fusion",
        "num_fusion_layers", "spatial_token_drop", "use_coordconv", "use_cbam", "pyramid_scales",
        "fusion_mode", "canonical_class_names", "learn_prototypes", "lr_branch", "weight_decay",
        "token_dropout", "branch_dropout", "epochs", "seed",
    )
    return all(best_cfg.get(k, defaults.get(k)) == last_cfg.get(k, defaults.get(k)) for k in keys)


def main() -> None:
    from model import DualStreamSigLIP2  # local import keeps train.py imports light

    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    best_path = os.path.join(cfg.drive_save_dir, BEST_MODEL)
    if not os.path.isfile(best_path):
        raise FileNotFoundError(f"{best_path} not found. Run train.py first.")

    ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    if ckpt.get("arch_version") != ARCH_VERSION:
        raise RuntimeError(
            f"{best_path} has arch_version={ckpt.get('arch_version')!r}, expected {ARCH_VERSION!r}. "
            f"Run train.py to archive the older checkpoint and train a {ARCH_VERSION} model."
        )

    saved_cfg = ckpt.get("config", {})
    dataset_name = saved_cfg.get("dataset", cfg.dataset)
    model_id = saved_cfg.get("model_id", cfg.model_id)
    embed_dim = int(saved_cfg.get("embed_dim", cfg.embed_dim))
    image_size = int(saved_cfg.get("image_size", cfg.image_size))
    branch_width = int(saved_cfg.get("branch_width", cfg.branch_width))
    token_dropout = float(saved_cfg.get("token_dropout", cfg.token_dropout))
    spatial_token_drop = bool(saved_cfg.get("spatial_token_drop", False))
    branch_dropout = float(saved_cfg.get("branch_dropout", cfg.branch_dropout))
    multilayer_fusion = bool(saved_cfg.get("multilayer_fusion", True))
    num_fusion_layers = int(saved_cfg.get("num_fusion_layers", 3))
    use_coordconv = bool(saved_cfg.get("use_coordconv", True))
    use_cbam = bool(saved_cfg.get("use_cbam", True))
    pyramid_scales = int(saved_cfg.get("pyramid_scales", 2))
    fusion_mode = str(saved_cfg.get("fusion_mode", "scalar"))
    alpha_init = float(saved_cfg.get("alpha_init", 0.05))
    canonical_names = bool(saved_cfg.get("canonical_class_names", True))
    learn_prototypes = bool(saved_cfg.get("learn_prototypes", False))

    cfg.dataset = dataset_name
    cfg.model_id = model_id
    cfg.image_size = image_size  # always evaluate checkpoint at its native training resolution & backbone norm
    ensure_dataset(cfg)
    n_tr, n_va, n_te = check_no_leakage(cfg)
    class_names = load_class_names(cfg.data_dir, dataset=dataset_name, canonical=canonical_names)
    test_loader = build_dataloader(cfg, split="test")

    model = DualStreamSigLIP2(
        model_id, class_names, embed_dim=embed_dim, device=str(device),
        precomputed_prototypes=ckpt["text_prototypes"],
        branch_width=branch_width, token_dropout=token_dropout,
        spatial_token_drop=spatial_token_drop,
        branch_dropout=branch_dropout, multilayer_fusion=multilayer_fusion,
        num_fusion_layers=num_fusion_layers,
        use_coordconv=use_coordconv, use_cbam=use_cbam,
        pyramid_scales=pyramid_scales, fusion_mode=fusion_mode,
        alpha_init=alpha_init, learn_prototypes=learn_prototypes,
        dataset=dataset_name,
    )
    model.load_trainable_state_dict(ckpt["model"])
    model.eval()

    last_ckpt = None
    last_path = os.path.join(cfg.drive_save_dir, LAST_MODEL)
    if os.path.isfile(last_path):
        cand = torch.load(last_path, map_location="cpu", weights_only=False)
        if cand.get("arch_version") == ARCH_VERSION and _configs_match_for_pair(saved_cfg, cand.get("config", {})):
            last_ckpt = cand

    results = _benchmark_test_set(model, last_ckpt, test_loader, device, image_size=image_size)
    base, best = results["base"], results["best"]

    trainable = sum(p.numel() for p in model.trainable_parameters())
    frozen = sum(p.numel() for p in model.frozen_parameters())
    total_params = trainable + frozen
    val_loss = ckpt.get("val_loss")
    val_top1 = ckpt.get("val_top1")
    val_parts = []
    if val_loss is not None and not math.isnan(float(val_loss)):
        val_parts.append(f"val_loss {float(val_loss):.4f}")
    if val_top1 is not None and not math.isnan(float(val_top1)):
        val_parts.append(f"val Top-1 {float(val_top1):.2f}%")
    val_note = f" ({', '.join(val_parts)})" if val_parts else ""

    lw = model.layer_weights()
    if lw is not None:
        w_str = "[" + ", ".join(f"{w:.3f}" for w in lw) + "]"
        fusion_line = f" Multi-layer patch fusion   : layers {model.selected_layers} | weights {w_str}"
    else:
        fusion_line = f" Multi-layer patch fusion   : False (final layer {model.selected_layers[0]} only)"

    lr_b = saved_cfg.get("lr_branch", cfg.lr_branch)
    wd_v = saved_cfg.get("weight_decay", cfg.weight_decay)
    ep_cfg = saved_cfg.get("epochs", cfg.epochs)
    seed_v = saved_cfg.get("seed", cfg.seed)
    arch_line = (f" Branch B switches          : coordconv={use_coordconv} | cbam={use_cbam} | "
                 f"scales={pyramid_scales} | patch_drop={spatial_token_drop} | "
                 f"canonical={canonical_names} | learn_proto={learn_prototypes}")
    hp_line = (f" Hyperparameters            : epochs={ep_cfg} | width={branch_width} | lr={lr_b:.1e} | "
               f"wd={wd_v:g} | drop={token_dropout:g}/{branch_dropout:g} | seed={seed_v}")
    peak_vram_gb = float(
        max(ckpt.get("peak_vram_gb", 0.0) or 0.0,
            (last_ckpt.get("peak_vram_gb", 0.0) if last_ckpt is not None else 0.0) or 0.0)
    )
    vram_str = f"{peak_vram_gb:.2f} GB" if peak_vram_gb > 0 else "N/A"

    line = "=" * 72
    base_lbl = "Frozen CLIP baseline" if model.is_clip else "Frozen SigLIP 2 baseline"
    rows = [
        line,
        f" {dataset_display_name(dataset_name)} official test split ({best['num_images']} images, untouched during training)",
        f" Split audit (0 overlap)    : train={n_tr} | val={n_va} | test={n_te}",
        f" Backbone & embedding dim   : {model_id} | vision={model.vision_dim} -> embed={model.embed_dim}",
        f" Selected best checkpoint   : epoch {ckpt.get('epoch', '?')}{val_note}",
        line,
        f" {'Model':<40}{'Top-1 (%)':>10}{'Top-5 (%)':>10}{'ms/img':>9}",
        f" {'-' * 70}",
        f" {base_lbl:<40}{base['top1']:>10.2f}{base['top5']:>10.2f}{base['ms_per_image']:>9.2f}",
        f" {'Dual-Stream (best val_loss ckpt)':<40}{best['top1']:>10.2f}{best['top5']:>10.2f}{best['ms_per_image']:>9.2f}",
    ]
    if "last" in results:
        last = results["last"]
        lbl = f"Dual-Stream (final epoch {last_ckpt.get('epoch', '?')})"
        rows.append(f" {lbl:<40}{last['top1']:>10.2f}{last['top5']:>10.2f}{last['ms_per_image']:>9.2f}")

    rows.extend([
        f" {'-' * 70}",
        f" Net Top-1 gain vs baseline : {best['top1'] - base['top1']:+.2f} pts (best val_loss ckpt)",
        f" Net Top-5 gain vs baseline : {best['top5'] - base['top5']:+.2f} pts (best val_loss ckpt)",
    ])
    if "last" in results:
        last = results["last"]
        rows.append(f" Final-epoch Top-1 gain     : {last['top1'] - base['top1']:+.2f} pts")
    rows.extend([
        f" Fusion gate ({fusion_mode:<7})      : {model.alpha_detail_str()}",
        f" Learned logit scale        : {model.logit_scale().item():.3f}",
        fusion_line,
        arch_line,
        hp_line,
        f" Trainable parameters       : {trainable:,}",
        f" Frozen parameters (vision) : {frozen:,}",
        f" Total parameters           : {total_params:,} ({100.0 * trainable / total_params:.2f}% trainable)",
        f" Peak training VRAM         : {vram_str}",
        f" Device                     : {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'}"
        f" | img {image_size} | batch size {cfg.batch_size}",
        line,
    ])
    report = "\n".join(rows) + "\n"
    print("\n" + report, end="")

    summary_path = os.path.join(cfg.drive_save_dir, EVAL_SUMMARY)
    _atomic_write_text(report, summary_path)
    print(f"[saved] summary written to {summary_path}")

    if getattr(cfg, "run_baselines", False):
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        import baselines
        print("\n[baselines] Running same-backbone frozen-VLM baseline suite (Table A3 / B1)...")
        baselines.main()


if __name__ == "__main__":
    main()
