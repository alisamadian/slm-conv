"""Benchmark the frozen SigLIP 2 baseline vs. the trained Dual-Stream model on CUB-200-2011."""

import os
import time
from typing import Dict, Optional

import torch
import torch.nn as nn
from tqdm.auto import tqdm

from config import BEST_MODEL, Config
from data_cub import build_dataloaders, ensure_cub200, load_cub_class_names


@torch.no_grad()
def run_evaluation(model, loader, device: torch.device, force_zero_alpha: bool = False,
                   criterion: Optional[nn.Module] = None, measure_latency: bool = False,
                   desc: str = "eval") -> Dict[str, float]:
    """Top-1 / Top-5 accuracy (%) over the whole loader, optional loss and GPU latency."""
    model.eval()
    use_cuda = device.type == "cuda"
    correct1 = correct5 = total = 0
    loss_sum = 0.0
    fwd_time = 0.0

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

        if criterion is not None:
            loss_sum += criterion(logits, labels).item() * labels.size(0)
        top5 = logits.topk(min(5, logits.size(1)), dim=1).indices
        hits = top5.eq(labels.unsqueeze(1))
        correct1 += hits[:, 0].sum().item()
        correct5 += hits.any(dim=1).sum().item()
        total += labels.size(0)

    return {
        "top1": 100.0 * correct1 / total,
        "top5": 100.0 * correct5 / total,
        "loss": loss_sum / total if criterion is not None else float("nan"),
        "ms_per_image": 1000.0 * fwd_time / total,
        "num_images": total,
    }


def main() -> None:
    from model import DualStreamSigLIP2  # local import keeps train.py imports light

    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    best_path = os.path.join(cfg.drive_save_dir, BEST_MODEL)
    if not os.path.isfile(best_path):
        raise FileNotFoundError(f"{best_path} not found. Run train.py first.")

    ensure_cub200(cfg.data_dir)
    class_names = load_cub_class_names(cfg.data_dir)
    _, test_loader = build_dataloaders(cfg, train=False)

    # Trusted, self-produced checkpoint (contains only small tensors + metadata).
    ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    model = DualStreamSigLIP2(cfg.model_id, class_names, embed_dim=cfg.embed_dim, device=str(device),
                              precomputed_prototypes=ckpt["text_prototypes"])
    model.load_trainable_state_dict(ckpt["model"])
    model.eval()

    # Warm-up so CUDA init / kernel selection is not counted in latency.
    warm = torch.randn(2, 3, cfg.image_size, cfg.image_size, device=device)
    with torch.no_grad():
        model(warm, force_zero_alpha=True)
        model(warm)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    base = run_evaluation(model, test_loader, device, force_zero_alpha=True,
                          measure_latency=True, desc="Baseline (frozen SigLIP 2)")
    dual = run_evaluation(model, test_loader, device, force_zero_alpha=False,
                          measure_latency=True, desc="Dual-Stream")

    trainable = sum(p.numel() for p in model.trainable_parameters())
    frozen = sum(p.numel() for p in model.vision_model.parameters())
    total = trainable + frozen

    line = "=" * 64
    print(f"\n{line}")
    print(f" CUB-200-2011 official test split ({dual['num_images']} images) | best epoch {ckpt.get('epoch', '?')}")
    print(line)
    print(f" {'Model':<34}{'Top-1 (%)':>10}{'Top-5 (%)':>10}{'ms/img':>9}")
    print(f" {'-' * 62}")
    print(f" {'Frozen SigLIP 2 baseline':<34}{base['top1']:>10.2f}{base['top5']:>10.2f}{base['ms_per_image']:>9.2f}")
    print(f" {'Dual-Stream (best_model.pt)':<34}{dual['top1']:>10.2f}{dual['top5']:>10.2f}{dual['ms_per_image']:>9.2f}")
    print(f" {'-' * 62}")
    print(f" Net Top-1 gain (Δ)         : {dual['top1'] - base['top1']:+.2f} pts")
    print(f" Net Top-5 gain (Δ)         : {dual['top5'] - base['top5']:+.2f} pts")
    print(f" Learned alpha              : {model.alpha.item():.4f}")
    print(f" Learned logit scale        : {model.logit_scale().item():.3f}")
    print(f" Trainable parameters       : {trainable:,}")
    print(f" Frozen parameters (vision) : {frozen:,}")
    print(f" Total parameters           : {total:,} ({100.0 * trainable / total:.2f}% trainable)")
    print(f" Device                     : {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'}"
          f" | batch size {cfg.batch_size}")
    print(line)


if __name__ == "__main__":
    main()
