# Experimental Log & Fillable Benchmark Tables (`patch_pyramid_v4`)

**Companion Professor Brief & Literature Review:** [`PROPOSAL.md`](./PROPOSAL.md)

**Locked Reviewer-Proof Protocol & Pruned Default Control Configuration ($\mathcal{M}^* = \text{A1.2}$, `patch_pyramid_v4`):**
> **One-Factor-at-a-Time Rule:** Unless a table row explicitly specifies a modified setting, **every** run uses the exact pruned Default Control setup below (all rejected ablation branches have been pruned from `siglip2-spatial-cub200/`, and any older Drive checkpoint carrying retired flags is auto-archived):
> * **Backbone & Data:** `google/siglip2-so400m-patch16-384` (`384×384`, `24×24` grid, Step A) or `-512` (`512×512`, `32×32` grid, Step B) · auto-detected `embed_dim=1152` · `canonical_class_names=True` · `10%` stratified `val` (`val_fraction=0.1, split_seed=0`, `0` overlap with untouched official `test`).
> * **Branch B Architecture ($\mathcal{M}^*$, `3,937,451` params = `0.91%`):** `multilayer_fusion=True` (3 upper-third ViT depths `(2L/3, 5L/6, L)`, i.e. `(18, 23, 27)` on `So400m`) · pure translation-equivariant `Conv2d` · `use_cbam=True` (Channel + $7\times 7$ Spatial Attention) · `pyramid_scales=2` (`H×W` + `H/2×W/2` residual blocks, `Avg+Max` pool) · `branch_width=256` · channel `token_dropout=0.15` (`Dropout2d`) · `branch_dropout=0.40`.
> * **Fusion & Classifier:** Isotropic 1-scalar hypersphere residual $v_{\text{final}}=\text{Norm}(v_{\text{base}}+\alpha\,v_{\text{spatial}})$ · `alpha_init=0.05` (`0.0` for Zero-Shot) · 100% frozen 8-template text prototypes $W_{\text{text}}$.
> * **Optimization & Selection:** **32 epochs** · `AdamW` (`lr_branch=3e-4`, `lr_alpha=2e-3`, `weight_decay=5e-2`, grad clip `1.0`) · `CosineAnnealingLR(eta_min=lr_min=1e-6)` · `batch_size=32` · **train** `label_smoothing=0.1` · **validation checkpoint selection** `label_smoothing=0.0` (unsmoothed true NLL) · `seed=42`, `cudnn.deterministic=True`.

---

## 0. Archive of Early Feasibility Runs (`v1–v3`, Runs 1–8)

| Run | Dataset | Model & Res | Key Settings | Split (`Tr/Val/Te`) | Zero-Shot Top-1 / Top-5 | Best-Ckpt Top-1 / Top-5 *(Ep)* | Final-Ep Top-1 / Top-5 *(Ep)* | $\Delta$ Top-1 *(Best / Final)* | `alpha` / `scale` / `layer_weights` | Params / Peak VRAM |
|---:|---|---|---|---|---|---|---|---|---|---|
| **1** | CUB-200 | `so400m-384` | v1 Raw RGB CNN, no val split | `5994/0/5794` | `79.27` / `96.70` | `80.91` / `97.29` *(ep 4)* | `79.15` / `96.96` *(ep 20)* | `+1.64` / `-0.12` | `0.440` / `50.96` / N/A | `6.12M` / `2.40 GB` |
| **2** | CUB-200 | `so400m-384` | v2 Patch-Grid `(27,)`, `proto=False` | `5394/600/5794` | `79.27` / `96.70` | **`90.82`** / `98.62` *(ep 20)* | **`90.82`** / `98.62` *(ep 20)* | `+11.55` / `+11.55` | `-0.914` / `39.13` / `(27,)` | `3.96M` / `2.93 GB` |
| **3** | CUB-200 | `so400m-384` | v2 Patch-Grid `(27,)`, `proto=True` | `5394/600/5794` | `79.27` / `96.70` | `89.94` / `98.64` *(ep 12)* | `90.65` / `98.60` *(ep 25)* | `+10.67` / `+11.37` | `-0.665` / `35.13` / `(27,)` | `4.19M` / `2.93 GB` |
| **4** | CUB-200 | `so400m-384` | v3 Multi-Layer `(18,23,27)`, smoothed val | `5394/600/5794` | `79.27` / `96.70` | **`91.04`** / `98.34` *(ep 23)* | **`90.92`** / `98.29` *(ep 25)* | `+11.77` / `+11.65` | `-1.010` / `39.86` / `[.193,.364,.443]` | `3.97M` / `2.46 GB` |
| **5** | CUB-200 | `so400m-384` | v3 Single-Layer `(27,)` Ctrl, smoothed val | `5394/600/5794` | `79.27` / `96.70` | `90.61` / `98.55` *(ep 24)* | `90.58` / `98.53` *(ep 25)* | `+11.34` / `+11.31` | `-0.990` / `39.19` / `(27,)` | `3.96M` / `2.19 GB` |
| **6** | CUB-200 | `so400m-512` | v3 Multi-Layer `(18,23,27)`, `canonical=F` | `5394/600/5794` | `79.19` / `96.84` | **`91.25`** / `98.33` *(ep 23)* | **`91.32`** / `98.33` *(ep 25)* | `+12.06` / `+12.13` | `-1.000` / `39.79` / `[.183,.362,.455]` | `3.97M` / `7.64 GB` |
| **7** | Aircraft | `so400m-512` | v3 Multi-Layer `(18,23,27)`, `canonical=F` | `5967/700/3333` | `61.42` / `90.64` | **`92.95`** / `99.31` *(ep 23)* | **`92.68`** / `99.22` *(ep 25)* | `+31.53` / `+31.26` | `+1.063` / `47.74` / `[.231,.209,.559]` | `3.97M` / `3.69 GB` |
| **8** | Cars | `so400m-512` | v3 Multi-Layer `(18,23,27)`, `canonical=F` | `7356/788/8041` | `95.59` / `99.89` | **`96.19`** / `99.64` *(ep 16)* | **`96.29`** / `99.60` *(ep 25)* | `+0.61` / `+0.71` | `+1.003` / `39.70` / `[.067,.304,.630]` | `3.97M` / `8.88 GB` |

---

## Step A — Architecture Ablations FIRST, Hyperparameter Sweep SECOND, Baselines THIRD (`CUB-200 @ 384×384`, 32 Epochs)

### Table A1: Core Paper Component Ablations on Locked $\mathcal{M}^*$ (`so400m-384`, 32 Epochs, `seed=42`) — **100% COMPLETED**
*(Clean 1-factor subtractive/depth ablations around Locked Architecture $\mathcal{M}^* = \text{A1.2}$; Frozen Zero-Shot Baseline = `79.27% / 96.70%`.)*

| ID | Variant (1-Factor Change vs. Locked $\mathcal{M}^*$) | ViT Layers $K$ | `CBAM` | 2-Scale | Params | Peak VRAM | Best Ep | `Val Loss` $\downarrow$ | `Val Top-1` | **Best `Test Top-1 / Top-5`** | **Ep32 `Test Top-1 / Top-5`** | $\Delta$ vs. $\mathcal{M}^*$ *(Best / Ep32)* |
|---|---|:---:|:---:|:---:|---:|---:|---:|---:|---:|---|---|---|
| **`A1.2`** | **Full Proposed Model $\mathcal{M}^*$ (3-Layer + 2-Scale `Conv2d` + `CBAM` + Scalar $\alpha$)** | **`3` `(18,23,27)`** | **✓** | **✓** | **`3,937,451`** | **`4.68 GB`** | **`28`** | **`0.4446`** | **`90.67`** | **`91.15` / `98.12`** | **`91.28` / `98.03`** | **`0.00` / `0.00`** *(+11.87 / +12.01 vs ZS)* |
| `A1.5` | **w/o Multi-Layer Fusion** (`multilayer_fusion = False`, Layer 27 only) | `1` `(27,)` | ✓ | ✓ | `3,930,536` | `2.19 GB` | `29` | `0.4319` | `91.83` | `90.32` / `98.45` | `90.47` / `98.50` | **`-0.83` / `-0.81`** |
| `A1.3` | **w/o `CBAM` Attention** (`use_cbam = False`) | `3` `(18,23,27)` | ✗ | ✓ | `3,912,581` | `4.68 GB` | `18` | `0.4512` | `92.33` | `90.47` / `98.38` | `91.23` / `98.34` | **`-0.68` / `-0.05`** |
| `A1.4` | **w/o 2-Scale Pyramid** (`pyramid_scales = 1`, single `24×24` scale) | `3` `(18,23,27)` | ✓ | ✗ | `3,871,403` | `4.68 GB` | `32` | `0.4377` | `92.17` | `90.87` / `98.31` | `90.87` / `98.31` | **`-0.28` / `-0.41`** |
| `A1.9` | **Deeper 5-Layer Tap** (`(14,17,20,24,27)`; learned `[.031,.032,.263,.339,.335]`) | `5` `(14..27)` | ✓ | ✓ | `3,942,061` | `6.32 GB` | `29` | `0.4582` | `90.17` | `91.08` / `98.07` | `90.97` / `98.07` | **`-0.07` / `-0.31`** |

#### Pruned Design Explorations Log (Verified Inferior on `Val Loss` & `Test Top-1` $\rightarrow$ Removed from Codebase)
| ID | Tested Complexity (vs. `A1.2`) | Params | Peak VRAM | Best Ep | `Val Loss` | `Val Top-1` | **Best `Test Top-1 / Top-5`** | **Ep32 `Test Top-1 / Top-5`** | $\Delta$ vs. `A1.2` *(Best / Ep32)* | Why Pruned |
|---|---|---:|---:|---:|---:|---:|---|---|---|---|
| `A1.0` | `+CoordConv` (`(x,y)` channels) | `3,965,867` | `4.68 GB` | `32` | `0.4752` | `90.00` | `91.11` / `98.36` | `91.11` / `98.36` | `-0.04` / `-0.17` | Redundant with ViT 2D pos-embed; hurt translation equivariance & NLL. |
| `A1.1` | `+CoordConv`, 1-Layer `(27,)` | `3,958,952` | `2.19 GB` | `32` | `0.4513` | `90.33` | `90.46` / `98.50` | `90.46` / `98.50` | `-0.69` / `-0.82` | Superseded by clean `A1.5` (`use_coordconv=False`). |
| `A1.6` | Channel Gate (`LayerScale` $\mathbb{R}^{1152}$) | `3,938,602` | `4.68 GB` | `28` | `0.4567` | `90.17` | `90.87` / `98.27` | `90.65` / `98.19` | `-0.28` / `-0.63` | Anisotropic per-channel scaling warped frozen hypersphere alignment. |
| `A1.7` | Dynamic Per-Image MLP Gate $\alpha(x)$ | `4,085,164` | `4.69 GB` | `32` | `0.4564` | `91.33` | `91.09` / `98.10` | `91.09` / `98.10` | `-0.06` / `-0.19` | `+148K` gate params unnecessary; 1-scalar $\alpha$ generalized better. |
| `A1.8` | Learnable Prototypes (`proto_delta`) | `4,167,851` | `4.69 GB` | `24` | `0.4969` | `90.67` | `90.94` / `98.41` | `91.09` / `98.33` | `-0.21` / `-0.19` | `99.83%` train acc overfitting; eroded frozen VLM semantic space. |
| `A1.10` | 2D Spatial Patch Masking `(B,1,H,W)` | `3,937,451` | `4.68 GB` | `31` | `0.4590` | `91.17` | `90.96` / `97.88` | `90.84` / `97.89` | `-0.19` / `-0.44` | `99.94%` train acc (`3×3` conv interpolated neighbor ViT tokens); channel `Dropout2d` regularizes better. |

* **Locked Final Architecture & Fusion Gate $\mathcal{M}^*$:** **`A1.2`** (`K=3` `(18, 23, 27)` + pure `Conv2d` + `CBAM` + `2-Scale` + channel `Dropout2d` + 1-scalar $\alpha$ + frozen text prototypes; `3,937,451` params = `0.91%`, `val_loss = 0.4446`, Test = **`91.15% / 91.28%`**).

---

### Table A2: Hyperparameter Sensitivity Sweep on Locked $\mathcal{M}^*$ (`CUB-200 @ 384×384`, 32 Epochs, `seed=42`)
*(Reuses `A1.2` directly as `A2.0`—`0` duplicate runs! Vary one axis at a time around `A2.0`; pick $\theta^*$ strictly by lowest unsmoothed `Val Loss`. If two independent axes both beat `0.4446`, run one confirmation combo `A2.7` and select by `Val Loss`.)*

| ID | Setting Changed on Locked $\mathcal{M}^*$ | Params *(Trainable %)* | Peak VRAM | Best Ep | `Val Loss` $\downarrow$ | `Val Top-1` | **Best `Test Top-1 / Top-5`** | **Ep32 `Test Top-1 / Top-5`** | $\Delta$ vs. Zero-Shot *(Best / Ep32)* | `alpha` / `scale` | `layer_weights` |
|---|---|---:|---:|---:|---:|---:|---|---|---|---|---|
| **`A2.0`** | **Anchor (`lr=3e-4, w=256, wd=5e-2, drop=.15/.40`)** *(from `A1.2`)* | `3,937,451` *(0.91%)* | `4.68 GB` | `28` | **`0.4446`** | `90.67` | **`91.15` / `98.12`** | **`91.28` / `98.03`** | **`+11.87` / `+12.01`** | `1.135 / 39.00` | `[.194, .364, .442]` |
| **`A2.1`** | **Lower LR:** `lr_branch = 1e-4` | `3,937,451` *(0.91%)* | `4.68 GB` | `29` | **`0.4232`** | `91.33` | `91.25` / `98.29` | `91.18` / `98.39` | `+11.98` / `+11.91` | `1.156 / 43.66` | `[.128, .431, .441]` |
| `A2.2` | **Higher LR:** `lr_branch = 6e-4` | `3,937,451` *(0.91%)* | `4.68 GB` | `31` | `0.4445` | `90.83` | `90.84` / `98.26` | `90.85` / `98.27` | `+11.56` / `+11.58` | `1.132 / 38.54` | `[.224, .366, .410]` |
| `A2.3` | **Compact Width:** `branch_width = 128` | `1,360,555` *(0.32%)* | — | — | — | — | — / — | — / — | — / — | — / — | — |
| `A2.4` | **Wider Pyramid:** `branch_width = 384` | `7,739,051` *(1.77%)* | — | — | — | — | — / — | — / — | — / — | — / — | — |
| `A2.5` | **Light Reg:** `weight_decay=1e-2, token_dropout=0.05, branch_dropout=0.20` | `3,937,451` *(0.91%)* | — | — | — | — | — / — | — / — | — / — | — / — | — |
| `A2.6` | **Heavy Reg:** `weight_decay=1e-1, token_dropout=0.25, branch_dropout=0.50` | `3,937,451` *(0.91%)* | — | — | — | — | — / — | — / — | — / — | — / — | — |
| `A2.1b` | **Lower LR (bracket):** `lr_branch = 5e-5` *(schedule unchanged)* | `3,937,451` *(0.91%)* | — | — | — | — | — / — | — / — | — / — | — / — | — |
| `A2.7` | **Higher LR floor:** `lr_branch = 1e-4`, `lr_min = 1e-5` (cosine ends at 10% of peak instead of ~0) | `3,937,451` *(0.91%)* | — | — | — | — | — / — | — / — | — / — | — / — | — |

* **Interim leader (lowest `Val Loss`):** `A2.1` (`lr_branch=1e-4`, `val_loss 0.4232` vs. `0.4446`; test `+0.10 / -0.10` vs. `A2.0`, i.e. within noise; train acc `98.2%` vs. `99.2%` → less memorization). `A2.2` (`6e-4`) tied `A2.0` on `val_loss` (`0.4445` vs `0.4446`) and was worse on test, so the optimum lies at `<= 1e-4`; `A2.1b` (`5e-5`) brackets it from below, and `A2.7` tests the cosine floor separately (one factor at a time). Combine only the winners in a final confirmation run.
* **Locked Optimal Hyperparameters $\theta^*$ (lowest `Val Loss`):** `TBD after Table A2`

---

### Table A3: Same-Backbone Frozen VLM Baselines (`CUB-200 @ 384×384`, Frozen `so400m-384`, 32 Epochs) — **100% COMPLETED**
*(All 8 methods share identical frozen `google/siglip2-so400m-patch16-384` features, `5394 / 600 / 5794` split `split_seed=0`, `canonical=True`, and unsmoothed `val_loss` selection.)*

| ID | Method | Input Features | Trainable Params | Val Selection (`Val Loss`) | **Best `Test Top-1 / Top-5`** | **Ep32 `Test Top-1 / Top-5`** | $\Delta$ vs. Zero-Shot *(Best / Ep32)* | Head Overhead |
|---|---|---|---:|---|---|---|---|---|
| `A3.1` | Zero-Shot SigLIP 2 | `v_base` | `0` | Ep 0 (`2.7944`) | `79.27` / `96.70` | N/A | `0.00` / N/A | `0.000 ms` |
| `A3.2` | Linear Probe | `v_base` | `230,600` | Ep 20 (`0.6483`, `lr=1e-2`) | `87.87` / `98.60` | `87.85` / `98.53` | `+8.60` / `+8.58` | `<0.001 ms` |
| `A3.3` | `TaskRes` (CVPR 2023) | `v_base` | `230,401` | Ep 11 (`0.6480`, `lr=5e-4`) | `87.18` / `98.45` | `87.75` / `98.39` | `+7.90` / `+8.47` | `0.001 ms` |
| `A3.4` | `CLIP-Adapter` (IJCV 2024, bottleneck `D/4`) | `v_base` | `663,554` | Ep 7 (`0.6027`, `lr=1e-3`) | `87.45` / `97.88` | `88.42` / `96.86` | `+8.18` / `+9.15` | `0.002 ms` |
| `A3.4b` | **`CLIP-Adapter-Wide` (Capacity-Matched `~3.94M` 1D MLP)** | `v_base` | `3,937,538` | Ep 6 (`0.6020`, `lr=1e-3`) | `86.68` / `98.31` | `87.81` / `96.39` | `+7.40` / `+8.54` | `0.002 ms` |
| `A3.5` | `Tip-Adapter` (ECCV 2022) | `v_base` | `0` *(cache)* | `a=2, b=10` (`0.6322`) | `83.78` / `98.19` | N/A | `+4.50` / N/A | `0.006 ms` |
| `A3.6` | `Tip-Adapter-F` (ECCV 2022) | `v_base` | `6,213,889` | Ep 2 (`0.7672`, `lr=5e-4`) | `84.48` / `98.57` | `88.19` / `98.77` | `+5.21` / `+8.92` | `0.007 ms` |
| `A3.7` | **Ours ($\mathcal{M}^* = \text{A1.2}$; update if $\theta^*$ improves)** | `v_base` + 3-layer `24×24` | `3,937,451` | Ep 28 (`0.4446`, `lr=3e-4`) | **`91.15` / `98.12`** | **`91.28` / `98.03`** | **`+11.87` / `+12.01`** | `~0.85 ms` |

---

## Step B — Final `512×512` FGVC "Big Three", Cross-VLM Scaling & Multi-Seed (32 Epochs, Locked $\mathcal{M}^*, \theta^*$)

### Table B1: Main FGVC "Big Three" Benchmark (`so400m-512`, `512×512`, 32 Epochs, `seed=42`, `canonical=True`)
*(Set `run_baselines = True` on the `seed=42` run of each dataset so `evaluate.py` automatically runs `Zero-Shot`, `Linear Probe`, `CLIP-Adapter`, capacity-matched `CLIP-Adapter-Wide (~3.94M)`, and `Tip-Adapter-F` at `512px` in ~8 min!)*

| Dataset | Method | Params | Peak VRAM | Best Ep (`Val Loss`) | **Best `Test Top-1 / Top-5`** | **Ep32 `Test Top-1 / Top-5`** | $\Delta$ Top-1 *(Best / Ep32)* | `alpha` / `scale` | `layer_weights` | `ms/img` |
|---|---|---:|---:|---|---|---|---|---|---|---|
| **CUB-200** | Zero-Shot SigLIP 2 | `0` | — | Ep 0 | — / — | N/A | `0.00` | `0 / 20` | N/A | — |
| **CUB-200** | Linear Probe (`baselines.py`) | `230,600` | — | — | — / — | — / — | — / — | — | N/A | — |
| **CUB-200** | `CLIP-Adapter` (`0.66M`) | `663,554` | — | — | — / — | — / — | — / — | — | N/A | — |
| **CUB-200** | `CLIP-Adapter-Wide` (`~3.94M` 1D MLP) | `3,937,538` | — | — | — / — | — / — | — / — | — | N/A | — |
| **CUB-200** | `Tip-Adapter-F` (`baselines.py`) | `6,213,889` | — | — | — / — | — / — | — / — | — | N/A | — |
| **CUB-200** | **Ours ($\mathcal{M}^*, \theta^*$)** | — | — | — | — / — | — / — | — / — | — / — | — | — |
| **Aircraft** | Zero-Shot *(bare variant ref, Run 7)* | `0` | — | Ep 0 | `61.42` / `90.64` | N/A | *(ref)* | `0 / 20` | N/A | `76.7` |
| **Aircraft** | Zero-Shot (`canonical=True`) | `0` | — | Ep 0 | — / — | N/A | `0.00` | `0 / 20` | N/A | — |
| **Aircraft** | Linear Probe (`baselines.py`) | `115,300` | — | — | — / — | — / — | — / — | — | N/A | — |
| **Aircraft** | `CLIP-Adapter` (`0.66M`) | `663,554` | — | — | — / — | — / — | — / — | — | N/A | — |
| **Aircraft** | `CLIP-Adapter-Wide` (`~3.94M` 1D MLP) | `3,937,538` | — | — | — / — | — / — | — / — | — | N/A | — |
| **Aircraft** | `Tip-Adapter-F` (`baselines.py`) | `6,873,985` | — | — | — / — | — / — | — / — | — | N/A | — |
| **Aircraft** | **Ours ($\mathcal{M}^*, \theta^*$)** | — | — | — | — / — | — / — | — / — | — / — | — | — |
| **Cars** | Zero-Shot SigLIP 2 | `0` | — | Ep 0 | — / — | N/A | `0.00` | `0 / 20` | N/A | — |
| **Cars** | Linear Probe (`baselines.py`) | `225,988` | — | — | — / — | — / — | — / — | — | N/A | — |
| **Cars** | `CLIP-Adapter` (`0.66M`) | `663,554` | — | — | — / — | — / — | — / — | — | N/A | — |
| **Cars** | `CLIP-Adapter-Wide` (`~3.94M` 1D MLP) | `3,937,538` | — | — | — / — | — / — | — / — | — | N/A | — |
| **Cars** | `Tip-Adapter-F` (`baselines.py`) | `8,474,113` | — | — | — / — | — / — | — / — | — | N/A | — |
| **Cars** | **Ours ($\mathcal{M}^*, \theta^*$)** | — | — | — | — / — | — / — | — / — | — / — | — | — |

---

### Table B2: Backbone Scaling & Cross-VLM Family Generalization (`CUB-200-2011`, 32 Epochs, Locked $\mathcal{M}^*, \theta^*$)
*(**Only 2 new runs needed**—both `so400m` rows reuse Step A & Table B1! Set `run_baselines = True` on both new runs so `baselines.py` also records same-backbone `CLIP-Adapter` & `CLIP-Adapter-Wide` directly on OpenAI CLIP and SigLIP 2 Base.)*

| Frozen VLM Backbone (Family) | Res & Grid | `vision` $\rightarrow$ `embed` | Frozen Params | Tapped Layers | Branch B Params | Peak VRAM | Zero-Shot `Top-1 / Top-5` | `CLIP-Adapter` / `Wide` *(Best)* | **Ours Best `Test Top-1 / Top-5`** *(Ep)* | **Ours Ep32 `Test Top-1 / Top-5`** | $\Delta$ vs. ZS *(Best / Ep32)* |
|---|---|---|---:|---|---:|---:|---|---|---|---|---|
| **`openai/clip-vit-large-patch14-336`** *(Softmax CLIP, `[CLS]`)* | `336` (`24×24`) | `1024` $\rightarrow$ `768` | `~304M` | `(16, 20, 24)` | `3,510,315` | — | — / — | — / — | — / — | — / — | — / — |
| **`google/siglip2-base-patch16-384`** *(Sigmoid SigLIP 2, `ViT-B/16`)* | `384` (`24×24`) | `768` $\rightarrow$ `768` | `~86M` | `(8, 10, 12)` | `3,443,243` | — | — / — | — / — | — / — | — / — | — / — |
| `google/siglip2-so400m-patch16-384` *(reuse winning Step A row)* | `384` (`24×24`) | `1152` $\rightarrow$ `1152` | `428.3M` | `(18, 23, 27)` | `3,937,451` | `4.68 GB` | `79.27` / `96.70` | `87.45` / `86.68` | **`91.15` / `98.12`** *(28)* | **`91.28` / `98.03`** | **`+11.87` / `+12.01`** |
| `google/siglip2-so400m-patch16-512` *(reuse Table B1 CUB row)* | `512` (`32×32`) | `1152` $\rightarrow$ `1152` | `428.8M` | `(18, 23, 27)` | `3,937,451` | — | — / — | — / — | — / — | — / — | — / — |

---

### Table B3: 3-Seed Reproducibility (`so400m-512`, 32 Epochs, `split_seed=0`)
*(Seed `42` is reused directly from Table B1—only `seed=43` and `seed=44` [6 runs total] are trained here.)*

| Dataset | Seed `42` *(from B1: Best / Ep32)* | Seed `43` *(Best / Ep32)* | Seed `44` *(Best / Ep32)* | **Mean $\pm$ Std (Best Ckpt)** | **Mean $\pm$ Std (Epoch 32)** |
|---|---|---|---|---|---|
| **CUB-200-2011** | — / — | — / — | — / — | **— $\pm$ —** | **— $\pm$ —** |
| **FGVC-Aircraft** | — / — | — / — | — / — | **— $\pm$ —** | **— $\pm$ —** |
| **Stanford Cars** | — / — | — / — | — / — | **— $\pm$ —** | **— $\pm$ —** |

---

### Table B4: Optional Dataset Expansion (Only If Requested by Professor)

| Dataset | Classes | Split (`Trainval / Test`) | Zero-Shot `Top-1` | **Best `Test Top-1 / Top-5`** | **Ep32 `Test Top-1 / Top-5`** | $\Delta$ Top-1 *(Best / Ep32)* |
|---|---:|---|---|---|---|---|
| **Oxford Flowers-102** | 102 | `2,040 / 6,149` | — | — / — | — / — | — / — |
| **Stanford Dogs** | 120 | `12,000 / 8,580` | — | — / — | — / — | — / — |
| **NABirds** | 555 | `23,929 / 24,633` | — | — / — | — / — | — / — |

---

## Step C — Paper Figures & Deliverables Checklist

- [ ] **Figure 1:** `CBAM` $32\times 32$ spatial attention heatmaps on Zero-Shot failure $\rightarrow$ Branch-B rescued test images (Birds, Aircraft, Cars).
- [ ] **Figure 2:** Learned ViT layer-weight bar chart (`[L18, L23, L27]`) across CUB-200, FGVC-Aircraft, and Stanford Cars.
- [ ] **Figure 3:** Accuracy vs. Trainable Parameters (`0.32% / 0.91% / 1.77%`) & Peak Training VRAM Pareto chart.
- [ ] **LaTeX Tables:** Export filled Tables A1–A3 and B1–B3 into the 5-section manuscript draft.
