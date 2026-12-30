"""Same-backbone frozen-VLM baseline suite (Zero-Shot, Linear Probe, TaskRes, CLIP-Adapter, Tip-Adapter, Tip-Adapter-F).

Extracts frozen SigLIP 2 ``v_base`` embeddings once across the deterministic train/val/test splits
(with zero data leakage), tunes/selects every baseline strictly by lowest unsmoothed ``val_loss`` on
the held-out 10% stratified validation split, and reports both Best Val-Loss Checkpoint and Final
Epoch (32) accuracies on the untouched official test split.
"""

import copy
import gc
import math
import os
import re
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from packaging import version
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm
from transformers import AutoModel, AutoProcessor

from config import BASELINES_SUMMARY, Config, dataset_display_name
from data_cub import (
    FineGrainedDataset,
    build_transforms,
    check_no_leakage,
    ensure_dataset,
    is_clip_backbone,
    load_class_names,
)
from model import PROMPT_TEMPLATES, ZERO_SHOT_SCALE, _pooled
from train import atomic_save, set_seed


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()


def _atomic_write_text(text: str, path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


@torch.no_grad()
def _extract_or_load_vbase_splits(cfg: Config, device: torch.device) -> Dict[str, torch.Tensor]:
    """Extract (or reload cached) frozen L2-normalised ``v_base`` features & text prototypes."""
    ensure_dataset(cfg)
    n_tr, n_va, n_te = check_no_leakage(cfg)
    class_names = load_class_names(cfg.data_dir, dataset=cfg.dataset, canonical=cfg.canonical_class_names)

    os.makedirs(cfg.drive_save_dir, exist_ok=True)
    cache_name = (
        f"vbase_cache_{cfg.dataset}_{_slug(cfg.model_id)}_{cfg.image_size}"
        f"_canon{int(cfg.canonical_class_names)}_s{cfg.split_seed}.pt"
    )
    cache_path = os.path.join(cfg.drive_save_dir, cache_name)
    if os.path.isfile(cache_path):
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        if (blob["F_train"].size(0) == n_tr
                and blob["F_val"].size(0) == n_va
                and blob["F_test"].size(0) == n_te
                and blob["W_text"].size(0) == len(class_names)):
            print(f"[cache] loaded frozen v_base splits from {cache_path} "
                  f"(embed_dim={blob['W_text'].size(1)})")
            return blob

    use_cuda = device.type == "cuda"
    frozen_dtype = torch.float16 if use_cuda else torch.float32
    dtype_kw = "dtype" if version.parse(transformers.__version__) >= version.parse("4.56.0") else "torch_dtype"
    full_model = AutoModel.from_pretrained(cfg.model_id, low_cpu_mem_usage=True, **{dtype_kw: frozen_dtype})
    full_model.eval().to(device)
    processor = AutoProcessor.from_pretrained(cfg.model_id)

    templates = PROMPT_TEMPLATES[cfg.dataset]
    max_len = 77 if is_clip_backbone(cfg.model_id) else 64
    protos = []
    for name in class_names:
        texts = [t.format(name).lower() for t in templates]
        inputs = processor(text=texts, padding="max_length", max_length=max_len,
                           truncation=True, return_tensors="pt")
        text_inputs = {k: v.to(device) for k, v in inputs.items() if k in ("input_ids", "attention_mask")}
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            feats = _pooled(full_model.get_text_features(**text_inputs))
        feats = F.normalize(feats.float(), dim=-1)
        protos.append(F.normalize(feats.mean(dim=0), dim=-1))
    w_text = torch.stack(protos, dim=0).cpu()

    vision_model = full_model.vision_model
    visual_projection = getattr(full_model, "visual_projection", None)
    del full_model, processor
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()
    vision_model.eval()
    if visual_projection is not None:
        visual_projection.eval()

    print(f"[backbone] {cfg.model_id} | detected embed_dim={w_text.size(1)} | caching deterministic v_base splits...")
    eval_tf = build_transforms(cfg.image_size, train=False, model_id=cfg.model_id)
    blob: Dict[str, torch.Tensor] = {"W_text": w_text}

    for split in ("train", "val", "test"):
        ds = FineGrainedDataset(
            cfg.data_dir, split=split, transform=eval_tf,
            val_fraction=cfg.val_fraction, split_seed=cfg.split_seed, dataset=cfg.dataset,
        )
        loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=use_cuda)
        feats_list, lbl_list = [], []
        for images, labels in tqdm(loader, desc=f"Extracting v_base [{split}]", leave=False):
            pv = images.to(device, dtype=frozen_dtype, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                pooled = _pooled(vision_model(pixel_values=pv))
                if visual_projection is not None:
                    pooled = visual_projection(pooled)
            feats_list.append(F.normalize(pooled.float(), dim=-1).cpu())
            lbl_list.append(labels.long().cpu())
        blob[f"F_{split}"] = torch.cat(feats_list, dim=0)
        blob[f"y_{split}"] = torch.cat(lbl_list, dim=0)

    del vision_model, visual_projection
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    atomic_save(blob, cache_path)
    print(f"[cache] saved frozen v_base splits -> {cache_path}")
    return blob


@torch.no_grad()
def _eval_logits(logits: torch.Tensor, labels: torch.Tensor,
                 criterion: Optional[nn.Module] = None) -> Dict[str, float]:
    loss = criterion(logits, labels).item() if criterion is not None else float("nan")
    top5 = logits.topk(min(5, logits.size(1)), dim=1).indices
    hits = top5.eq(labels.unsqueeze(1))
    n = labels.size(0)
    return {
        "loss": loss,
        "top1": 100.0 * hits[:, 0].sum().item() / n,
        "top5": 100.0 * hits.any(dim=1).sum().item() / n,
    }


@torch.no_grad()
def _measure_head_overhead_ms(head_fn, f_test: torch.Tensor, device: torch.device, batch_size: int = 256) -> float:
    use_cuda = device.type == "cuda"
    _ = head_fn(f_test[: min(8, f_test.size(0))])
    if use_cuda:
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for s in range(0, f_test.size(0), batch_size):
        _ = head_fn(f_test[s:s + batch_size])
    if use_cuda:
        torch.cuda.synchronize(device)
    return 1000.0 * (time.perf_counter() - t0) / f_test.size(0)


# --------------------------------------------------------------------------- #
# Baseline Head Definitions
# --------------------------------------------------------------------------- #
class LinearProbeHead(nn.Module):
    def __init__(self, embed_dim: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(embed_dim, num_classes, bias=True)

    def forward(self, v_base: torch.Tensor) -> torch.Tensor:
        return self.fc(v_base)


class TaskResHead(nn.Module):
    """Yu et al., CVPR 2023: frozen text prototypes + learnable additive residual."""

    def __init__(self, w_text: torch.Tensor):
        super().__init__()
        self.register_buffer("w_text", w_text.clone().float())
        self.proto_delta = nn.Parameter(torch.zeros_like(self.w_text))
        self.log_scale = nn.Parameter(torch.tensor(math.log(ZERO_SHOT_SCALE), dtype=torch.float32))

    def forward(self, v_base: torch.Tensor) -> torch.Tensor:
        w = F.normalize(self.w_text + self.proto_delta, dim=-1)
        scale = self.log_scale.clamp(math.log(5.0), math.log(60.0)).exp()
        return scale * (v_base @ w.T)


class CLIPAdapterHead(nn.Module):
    """Gao et al., IJCV 2024: 2-layer MLP residual adapter on frozen v_base (bottleneck or wide)."""

    def __init__(self, w_text: torch.Tensor, reduction: int = 4, alpha_init: float = 0.2,
                 hidden_dim: Optional[int] = None):
        super().__init__()
        d = w_text.size(1)
        hidden = int(hidden_dim) if hidden_dim is not None else max(d // reduction, 16)
        self.register_buffer("w_text", w_text.clone().float())
        self.fc1 = nn.Linear(d, hidden, bias=False)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(hidden, d, bias=False)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init), dtype=torch.float32))
        self.log_scale = nn.Parameter(torch.tensor(math.log(ZERO_SHOT_SCALE), dtype=torch.float32))

    def forward(self, v_base: torch.Tensor) -> torch.Tensor:
        v_adapt = F.normalize(self.fc2(self.act(self.fc1(v_base))), dim=-1)
        v_final = F.normalize(v_base + self.alpha * v_adapt, dim=-1)
        scale = self.log_scale.clamp(math.log(5.0), math.log(60.0)).exp()
        return scale * (v_final @ self.w_text.T)


class TipAdapterFHead(nn.Module):
    """Zhang et al., ECCV 2022: fine-tuned training-set key-value cache over frozen v_base."""

    def __init__(self, w_text: torch.Tensor, f_train: torch.Tensor, y_train: torch.Tensor,
                 num_classes: int, alpha: float, beta: float):
        super().__init__()
        self.register_buffer("w_text", w_text.clone().float())
        one_hot = F.one_hot(y_train, num_classes=num_classes).float()
        self.register_buffer("values", one_hot)
        self.cache_keys = nn.Parameter(f_train.clone().float())
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.log_scale = nn.Parameter(torch.tensor(math.log(ZERO_SHOT_SCALE), dtype=torch.float32))

    def forward(self, v_base: torch.Tensor) -> torch.Tensor:
        scale = self.log_scale.clamp(math.log(5.0), math.log(60.0)).exp()
        base_logits = scale * (v_base @ self.w_text.T)
        sim = v_base @ self.cache_keys.T
        affinity = torch.exp((-self.beta * (1.0 - sim)).clamp(max=20.0))
        return base_logits + self.alpha * (affinity @ self.values)


def _train_parametric_head(
    build_fn,
    lr_grid: Tuple[float, ...],
    weight_decay: float,
    f_train: torch.Tensor,
    y_train: torch.Tensor,
    f_val: torch.Tensor,
    y_val: torch.Tensor,
    f_test: torch.Tensor,
    y_test: torch.Tensor,
    cfg: Config,
    device: torch.device,
) -> Dict[str, object]:
    """Train across candidate LRs for ``cfg.epochs`` and pick strictly by lowest unsmoothed val_loss."""
    train_crit = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    val_crit = nn.CrossEntropyLoss(label_smoothing=0.0)
    ds = TensorDataset(f_train, y_train)

    best_overall = None
    for lr in lr_grid:
        set_seed(cfg.seed)
        head = build_fn().to(device)
        decay_params, nodecay_params = [], []
        for name, p in head.named_parameters():
            if not p.requires_grad:
                continue
            if name in ("alpha", "log_scale") or p.ndim < 2:
                nodecay_params.append(p)
            else:
                decay_params.append(p)
        groups = []
        if decay_params:
            groups.append({"params": decay_params, "lr": lr, "weight_decay": weight_decay})
        if nodecay_params:
            groups.append({"params": nodecay_params, "lr": min(lr, 2e-3), "weight_decay": 0.0})

        optimizer = torch.optim.AdamW(groups)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-6)
        gen = torch.Generator()
        loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, generator=gen)

        best_val_loss = float("inf")
        best_val_top1 = -1.0
        best_ep = 0
        best_state = None

        for epoch in range(1, cfg.epochs + 1):
            head.train()
            gen.manual_seed(cfg.seed + epoch)
            for xb, yb in loader:
                xb = xb.to(device)
                yb = yb.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = train_crit(head(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            head.eval()
            val_res = _eval_logits(head(f_val), y_val, val_crit)
            if (val_res["loss"] < best_val_loss) or (
                val_res["loss"] == best_val_loss and val_res["top1"] > best_val_top1
            ):
                best_val_loss = val_res["loss"]
                best_val_top1 = val_res["top1"]
                best_ep = epoch
                best_state = copy.deepcopy(head.state_dict())

        last_state = copy.deepcopy(head.state_dict())
        if best_overall is None or best_val_loss < best_overall["val_loss"]:
            best_overall = {
                "lr": lr,
                "best_ep": best_ep,
                "val_loss": best_val_loss,
                "val_top1": best_val_top1,
                "best_state": best_state,
                "last_state": last_state,
                "n_params": sum(p.numel() for p in head.parameters() if p.requires_grad),
            }

    # Final single test evaluation on the val-selected model & its Epoch-32 snapshot (zero test peeking).
    eval_head = build_fn().to(device)
    eval_head.load_state_dict(best_overall["best_state"])
    eval_head.eval()
    best_test = _eval_logits(eval_head(f_test), y_test)
    overhead_ms = _measure_head_overhead_ms(eval_head, f_test, device)

    eval_head.load_state_dict(best_overall["last_state"])
    eval_head.eval()
    last_test = _eval_logits(eval_head(f_test), y_test)

    return {
        "params": best_overall["n_params"],
        "best_note": f"ep {best_overall['best_ep']} (loss {best_overall['val_loss']:.4f}, lr={best_overall['lr']:g})",
        "best_top1": best_test["top1"],
        "best_top5": best_test["top5"],
        "last_top1": last_test["top1"],
        "last_top5": last_test["top5"],
        "overhead_ms": overhead_ms,
    }


@torch.no_grad()
def _run_tip_adapter_cache(
    w_text: torch.Tensor,
    f_train: torch.Tensor,
    y_train: torch.Tensor,
    f_val: torch.Tensor,
    y_val: torch.Tensor,
    f_test: torch.Tensor,
    y_test: torch.Tensor,
    num_classes: int,
    device: torch.device,
) -> Tuple[Dict[str, object], float, float]:
    """Training-free Tip-Adapter with (alpha, beta) selected strictly by val_loss."""
    val_crit = nn.CrossEntropyLoss(label_smoothing=0.0)
    values = F.one_hot(y_train, num_classes=num_classes).float()
    val_base = ZERO_SHOT_SCALE * (f_val @ w_text.T)
    val_sim = f_val @ f_train.T

    best = None
    for beta in (0.5, 1.0, 2.0, 3.5, 5.0, 7.5, 10.0, 15.0):
        aff_val = torch.exp((-beta * (1.0 - val_sim)).clamp(max=20.0)) @ values
        for alpha in (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0):
            res = _eval_logits(val_base + alpha * aff_val, y_val, val_crit)
            if best is None or res["loss"] < best["loss"] or (
                res["loss"] == best["loss"] and res["top1"] > best["top1"]
            ):
                best = {"loss": res["loss"], "top1": res["top1"], "alpha": alpha, "beta": beta}

    a_star, b_star = best["alpha"], best["beta"]

    def _tip_fn(x: torch.Tensor) -> torch.Tensor:
        sim = x @ f_train.T
        aff = torch.exp((-b_star * (1.0 - sim)).clamp(max=20.0)) @ values
        return ZERO_SHOT_SCALE * (x @ w_text.T) + a_star * aff

    test_res = _eval_logits(_tip_fn(f_test), y_test)
    overhead_ms = _measure_head_overhead_ms(_tip_fn, f_test, device)
    summary = {
        "params": 0,
        "best_note": f"val a={a_star:g}, b={b_star:g} (loss {best['loss']:.4f})",
        "best_top1": test_res["top1"],
        "best_top5": test_res["top5"],
        "last_top1": None,
        "last_top5": None,
        "overhead_ms": overhead_ms,
    }
    return summary, a_star, b_star


def main() -> None:
    cfg = Config()
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    blob = _extract_or_load_vbase_splits(cfg, device)
    w_text = blob["W_text"].to(device)
    f_train, y_train = blob["F_train"], blob["y_train"]
    f_val, y_val = blob["F_val"].to(device), blob["y_val"].to(device)
    f_test, y_test = blob["F_test"].to(device), blob["y_test"].to(device)

    embed_dim = int(w_text.size(1))
    num_classes = int(w_text.size(0))
    val_crit = nn.CrossEntropyLoss(label_smoothing=0.0)

    # 1) Zero-Shot SigLIP 2
    zs_val = _eval_logits(ZERO_SHOT_SCALE * (f_val @ w_text.T), y_val, val_crit)
    zs_test = _eval_logits(ZERO_SHOT_SCALE * (f_test @ w_text.T), y_test)
    zs_base = zs_test["top1"]

    zs_label = "Zero-Shot CLIP" if is_clip_backbone(cfg.model_id) else "Zero-Shot SigLIP 2"
    records: List[Tuple[str, Dict[str, object]]] = [
        (zs_label, {
            "params": 0,
            "best_note": f"ep 0 (loss {zs_val['loss']:.4f})",
            "best_top1": zs_test["top1"],
            "best_top5": zs_test["top5"],
            "last_top1": None,
            "last_top5": None,
            "overhead_ms": 0.0,
        })
    ]

    # 2) Linear Probe
    print("[baselines] running Linear Probe...")
    records.append(("Linear Probe", _train_parametric_head(
        lambda: LinearProbeHead(embed_dim, num_classes),
        lr_grid=(1e-3, 1e-2, 5e-2), weight_decay=1e-4,
        f_train=f_train, y_train=y_train, f_val=f_val, y_val=y_val,
        f_test=f_test, y_test=y_test, cfg=cfg, device=device,
    )))

    # 3) TaskRes (CVPR 2023)
    print("[baselines] running TaskRes...")
    records.append(("TaskRes (CVPR 2023)", _train_parametric_head(
        lambda: TaskResHead(w_text),
        lr_grid=(5e-4, 2e-3, 1e-2), weight_decay=1e-2,
        f_train=f_train, y_train=y_train, f_val=f_val, y_val=y_val,
        f_test=f_test, y_test=y_test, cfg=cfg, device=device,
    )))

    # 4) CLIP-Adapter (IJCV 2024, standard D/4 bottleneck)
    print("[baselines] running CLIP-Adapter...")
    records.append(("CLIP-Adapter (IJCV 2024)", _train_parametric_head(
        lambda: CLIPAdapterHead(w_text, reduction=4, alpha_init=0.2),
        lr_grid=(3e-4, 1e-3, 3e-3), weight_decay=cfg.weight_decay,
        f_train=f_train, y_train=y_train, f_val=f_val, y_val=y_val,
        f_test=f_test, y_test=y_test, cfg=cfg, device=device,
    )))

    # 4b) CLIP-Adapter-Wide (~3.94M capacity-matched 1D MLP on v_base to match Branch B param budget)
    wide_hidden = max(embed_dim, int(round(3_937_450 / (2 * embed_dim))))
    print(f"[baselines] running CLIP-Adapter-Wide (hidden={wide_hidden}, ~3.94M capacity-matched)...")
    records.append(("CLIP-Adapter-Wide (~3.94M)", _train_parametric_head(
        lambda: CLIPAdapterHead(w_text, alpha_init=0.2, hidden_dim=wide_hidden),
        lr_grid=(3e-4, 1e-3, 3e-3), weight_decay=cfg.weight_decay,
        f_train=f_train, y_train=y_train, f_val=f_val, y_val=y_val,
        f_test=f_test, y_test=y_test, cfg=cfg, device=device,
    )))

    # 5) Tip-Adapter (ECCV 2022, training-free)
    print("[baselines] running Tip-Adapter (training-free)...")
    f_tr_dev = f_train.to(device)
    y_tr_dev = y_train.to(device)
    tip_res, a_star, b_star = _run_tip_adapter_cache(
        w_text, f_tr_dev, y_tr_dev, f_val, y_val, f_test, y_test, num_classes, device
    )
    records.append(("Tip-Adapter (ECCV 2022)", tip_res))

    # 6) Tip-Adapter-F (ECCV 2022, fine-tuned cache)
    print("[baselines] running Tip-Adapter-F...")
    records.append(("Tip-Adapter-F (ECCV 2022)", _train_parametric_head(
        lambda: TipAdapterFHead(w_text, f_tr_dev, y_tr_dev, num_classes, a_star, b_star),
        lr_grid=(5e-4, 1e-3, 3e-3), weight_decay=1e-4,
        f_train=f_train, y_train=y_train, f_val=f_val, y_val=y_val,
        f_test=f_test, y_test=y_test, cfg=cfg, device=device,
    )))

    line = "=" * 114
    rows = [
        line,
        f" Same-Backbone Frozen-VLM Baselines | {dataset_display_name(cfg.dataset)} | {cfg.model_id} @ {cfg.image_size}px",
        f" Split (0 overlap): train={f_train.size(0)} | val={f_val.size(0)} | test={f_test.size(0)} | "
        f"embed_dim={embed_dim} | epochs={cfg.epochs} | canonical_names={cfg.canonical_class_names} | seed={cfg.seed}",
        line,
        f" {'Method':<26}{'Params':>11}  {'Val Selection':<28}{'Best Top1/5':>14}{'Ep32 Top1/5':>14}{'dTop1 (B/L)':>13}{'ms/img':>8}",
        f" {'-' * 112}",
    ]
    for name, r in records:
        b_str = f"{r['best_top1']:5.2f}/{r['best_top5']:5.2f}"
        if r["last_top1"] is None:
            l_str = "     N/A      "
            d_str = f"{r['best_top1'] - zs_base:+5.2f} /  N/A "
        else:
            l_str = f"{r['last_top1']:5.2f}/{r['last_top5']:5.2f}"
            d_str = f"{r['best_top1'] - zs_base:+5.2f}/{r['last_top1'] - zs_base:+5.2f}"
        rows.append(
            f" {name:<26}{r['params']:>11,}  {r['best_note']:<28}{b_str:>14}{l_str:>14}{d_str:>13}{r['overhead_ms']:>8.3f}"
        )
    rows.append(line)
    report = "\n".join(rows) + "\n"
    print("\n" + report, end="")

    out_path = os.path.join(cfg.drive_save_dir, BASELINES_SUMMARY)
    _atomic_write_text(report, out_path)
    print(f"[saved] baselines summary written to {out_path}")


if __name__ == "__main__":
    main()
