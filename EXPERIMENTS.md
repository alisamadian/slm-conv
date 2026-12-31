# Experimental Log & Fillable Benchmark Tables (`patch_pyramid_v4`)

**Companion Professor Brief & Literature Review:** [`PROPOSAL.md`](./PROPOSAL.md)

**Locked Reviewer-Proof Protocol & Default Control Configuration (`patch_pyramid_v4`, Pruned Anchor `A1.2`):**
> **One-Factor-at-a-Time Rule:** Unless a table row explicitly specifies a modified flag/value, **every** run from `A1.2` onward uses the exact pruned Default Control setup below:
> * **Backbone & Data:** `google/siglip2-so400m-patch16-384` (`384×384`, `24×24` grid, Step A) or `-512` (`512×512`, `32×32` grid, Step B) · auto-detected `embed_dim=1152` · `canonical_class_names=True` · `10%` stratified `val` (`val_fraction=0.1, split_seed=0`, 0 overlap with untouched official `test`).
> * **Branch B Architecture:** `multilayer_fusion=True` (3 ViT depths `(18, 23, 27)`) · **`use_coordconv=False`** (translation-equivariant `Conv2d`; `CoordConv` was pruned in `A1.2` after pure `Conv2d` improved `val_loss` `0.4752` $\rightarrow$ `0.4446` and Test Top-1 `91.11%` $\rightarrow$ `91.15% / 91.28%`) · `use_cbam=True` (Channel + $7\times 7$ Spatial Attention) · `pyramid_scales=2` (full + stride-2 half grid, `Avg+Max` pool) · `branch_width=256` · `token_dropout=0.15` · `branch_dropout=0.40`.
> * **Fusion & Classifier:** `fusion_mode="scalar"` ($v_{\text{final}}=\text{Norm}(v_{\text{base}}+\alpha v_{\text{spatial}})$) · `alpha_init=0.05` (`0.0` for Zero-Shot) · `learn_prototypes=False` (100% frozen 8-template text prototypes).
> * **Optimization & Selection:** **32 epochs** · `AdamW` (`lr_branch=3e-4`, `lr_alpha=2e-3`, `weight_decay=5e-2`, grad clip `1.0`) · `CosineAnnealingLR(eta_min=1e-6)` · `batch_size=32` · **train** `label_smoothing=0.1` · **validation checkpoint selection** `label_smoothing=0.0` (unsmoothed NLL) · `seed=42`, `cudnn.deterministic=True`.

---

## 0. Archive of Completed Feasibility Runs (`v1–v3`, Runs 1–8)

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

## Step A — Architecture & Fusion Ablations FIRST, Tuning SECOND, Baselines THIRD (`CUB-200 @ 384×384`, 32 Epochs)

### Table A1: Component & Fusion-Gate Ablations (`so400m-384`, 32 Epochs, `seed=42`)
*Pruning Update: Removing `CoordConv` (`A1.2`) improved `val_loss` (`0.4752` $\rightarrow$ `0.4446`), `val_top1` (`90.00%` $\rightarrow$ `90.67%`), and `Test Top-1` (`91.11%` $\rightarrow$ `91.15% / 91.28%`). **`A1.2` (`use_coordconv=False`) is therefore promoted to our Pruned Default Anchor**, and `A1.3–A1.8` test clean 1-factor ablations on `A1.2` so the final paper never needs to include `CoordConv`.*

| ID | Variant (1-Factor Change vs. Pruned Anchor `A1.2`) | ViT Layers $K$ | `CoordConv` | `CBAM` | 2-Scale | Fusion Mode | Frozen Proto | Params | Peak VRAM | Best Ep | `Val Loss` $\downarrow$ | `Val Top-1` | **Best `Test Top-1 / Top-5`** | **Ep32 `Test Top-1 / Top-5`** | $\Delta$ vs. `A1.2` *(Best / Ep32)* |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|---|---|---|
| `A1.0` | *(Pre-prune)* `+CoordConv` (`use_coordconv = True`) | `3` `(18,23,27)` | ✓ | ✓ | ✓ | `scalar` | ✓ | `3,965,867` | `4.68 GB` | `32` | `0.4752` | `90.00` | `91.11` / `98.36` | `91.11` / `98.36` | `-0.04` / `-0.17` |
| `A1.1` | *(Pre-prune)* `+CoordConv`, `multilayer_fusion = False` | `1` `(27,)` | ✓ | ✓ | ✓ | `scalar` | ✓ | `3,958,952` | `2.19 GB` | `32` | `0.4513` | `90.33` | `90.46` / `98.50` | `90.46` / `98.50` | `-0.69` / `-0.82` |
| `A1.2` | **Pruned Full Anchor** (`use_coordconv = False`) | `3` `(18,23,27)` | ✗ | ✓ | ✓ | `scalar` | ✓ | `3,937,451` | `4.68 GB` | `28` | **`0.4446`** | **`90.67`** | **`91.15` / `98.12`** | **`91.28` / `98.03`** | `0.00` / `0.00` *(+11.87 / +12.01 vs ZS)* |
| `A1.3` | **w/o `CBAM`** (`use_cbam = False`) | `3` `(18,23,27)` | ✗ | ✗ | ✓ | `scalar` | ✓ | `3,912,581` | `4.68 GB` | `18` | `0.4512` | `92.33` | `90.47` / `98.38` | `91.23` / `98.34` | **`-0.68`** / `-0.05` |
| `A1.4` | **w/o 2-Scale Pyramid** (`pyramid_scales = 1`) | `3` `(18,23,27)` | ✗ | ✓ | ✗ | `scalar` | ✓ | `3,871,403` | `4.68 GB` | `32` | `0.4377` | `92.17` | `90.87` / `98.31` | `90.87` / `98.31` | **`-0.28` / `-0.41`** |
| `A1.5` | **w/o Multi-Layer Fusion** (`multilayer_fusion = False`) | `1` `(27,)` | ✗ | ✓ | ✓ | `scalar` | ✓ | `3,930,536` | `2.19 GB` | `29` | `0.4319` | `91.83` | `90.32` / `98.45` | `90.47` / `98.50` | **`-0.83` / `-0.81`** |
| `A1.6` | **Channel Gate (`LayerScale`)** (`fusion_mode = "channel"`) | `3` `(18,23,27)` | ✗ | ✓ | ✓ | `channel` | ✓ | `3,938,602` | `4.68 GB` | `28` | `0.4567` | `90.17` | `90.87` / `98.27` | `90.65` / `98.19` | **`-0.28` / `-0.63`** |
| `A1.7` | **Dynamic MLP Gate** (`fusion_mode = "dynamic"`) | `3` `(18,23,27)` | ✗ | ✓ | ✓ | `dynamic` | ✓ | `4,085,164` | `4.69 GB` | `32` | `0.4564` | `91.33` | `91.09` / `98.10` | `91.09` / `98.10` | **`-0.06` / `-0.19`** |
| `A1.8` | **Learnable Prototypes** (`learn_prototypes = True`) | `3` `(18,23,27)` | ✗ | ✓ | ✓ | `scalar` | ✗ | `4,167,851` | `4.69 GB` | `24` | `0.4969` | `90.67` | `90.94` / `98.41` | `91.09` / `98.33` | **`-0.21` / `-0.19`** |
| `A1.9` | **5-Layer Upper Fusion** (`num_fusion_layers = 5`) | `5` `(14,17,20,24,27)` | ✗ | ✓ | ✓ | `scalar` | ✓ | `3,942,061` | `6.32 GB` | `29` | `0.4582` | `90.17` | `91.08` / `98.07` | `90.97` / `98.07` | **`-0.07` / `-0.31`** |
| `A1.10` | **2D Spatial Patch Masking** (`spatial_token_drop = True`, `(B,1,H,W)`) | `3` `(18,23,27)` | ✗ | ✓ | ✓ | `scalar` | ✓ | `3,937,451` | — | — | — | — | — / — | — / — | — / — |

* **Locked Final Architecture & Fusion Gate $\mathcal{M}^*$ (lowest `Val Loss` in Table A1):** `TBD after Table A1`

---

### Table A2: Hyperparameter Sensitivity Sweep on Locked $\mathcal{M}^*$ (`CUB-200 @ 384×384`, 32 Epochs, `seed=42`)
*(Reuses the winning $\mathcal{M}^*$ row from Table A1 as `A2.0`—0 duplicate runs! Pick $\theta^*$ strictly by lowest `Val Loss`.)*

| ID | Setting Changed on $\mathcal{M}^*$ | Params | Peak VRAM | Best Ep | `Val Loss` $\downarrow$ | `Val Top-1` | **Best `Test Top-1 / Top-5`** | **Ep32 `Test Top-1 / Top-5`** | $\Delta$ vs. Zero-Shot *(Best / Ep32)* | `alpha` / `scale` | `layer_weights` |
|---|---|---:|---:|---:|---:|---:|---|---|---|---|---|
| `A2.0` | Anchor (`lr=3e-4, w=256, wd=5e-2, drop=.15/.40`) | *(reuse winning A1 row)* | — | — | — | — | — / — | — / — | — / — | — / — | — |
| `A2.1` | `lr_branch = 1e-4` | — | — | — | — | — | — / — | — / — | — / — | — / — | — |
| `A2.2` | `lr_branch = 6e-4` | — | — | — | — | — | — / — | — / — | — / — | — / — | — |
| `A2.3` | `branch_width = 128` | — | — | — | — | — | — / — | — / — | — / — | — / — | — |
| `A2.4` | `branch_width = 384` | — | — | — | — | — | — / — | — / — | — / — | — / — | — |
| `A2.5` | Light Reg (`wd=1e-2, drop=.05/.20`) | — | — | — | — | — | — / — | — / — | — / — | — / — | — |
| `A2.6` | Heavy Reg (`wd=1e-1, drop=.25/.50`) | — | — | — | — | — | — / — | — / — | — / — | — / — | — |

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
| `A3.7` | **Ours (`A1.2` Pruned Anchor; update if $\mathcal{M}^*,\theta^*$ improves)** | `v_base` + 3-layer `24×24` | `3,937,451` | Ep 28 (`0.4446`, `lr=3e-4`) | **`91.15` / `98.12`** | **`91.28` / `98.03`** | **`+11.87` / `+12.01`** | `~0.85 ms` |

---

## Step B — Final `512×512` FGVC "Big Three", Scaling & Multi-Seed (32 Epochs, Locked $\mathcal{M}^*, \theta^*$)

### Table B1: Main FGVC "Big Three" Benchmark (`so400m-512`, `512×512`, 32 Epochs, `seed=42`)
*(Baseline rows per dataset are produced automatically by running `!python baselines.py` at `512px`.)*

| Dataset | Method | Params | Peak VRAM | Best Ep (`Val Loss`) | **Best `Test Top-1 / Top-5`** | **Ep32 `Test Top-1 / Top-5`** | $\Delta$ Top-1 *(Best / Ep32)* | `alpha` / `scale` | `layer_weights` | `ms/img` |
|---|---|---:|---:|---|---|---|---|---|---|---|
| **CUB-200** | Zero-Shot (`canonical=True`) | `0` | — | Ep 0 | — / — | N/A | `0.00` | `0 / 20` | N/A | — |
| **CUB-200** | `CLIP-Adapter` (`baselines.py`) | `663,554` | — | — | — / — | — / — | — / — | — | N/A | — |
| **CUB-200** | `Tip-Adapter-F` (`baselines.py`) | `6,213,889` | — | — | — / — | — / — | — / — | — | N/A | — |
| **CUB-200** | **Ours (`canonical=True`)** | — | — | — | — / — | — / — | — / — | — / — | — | — |
| **Aircraft** | Zero-Shot (`canonical=False`) | `0` | — | Ep 0 | `61.42` / `90.64` | N/A | *(ref)* | `0 / 20` | N/A | `76.7` |
| **Aircraft** | Zero-Shot (`canonical=True`) | `0` | — | Ep 0 | — / — | N/A | `0.00` | `0 / 20` | N/A | — |
| **Aircraft** | `CLIP-Adapter` (`canonical=True`) | `663,554` | — | — | — / — | — / — | — / — | — | N/A | — |
| **Aircraft** | `Tip-Adapter-F` (`canonical=True`) | `6,873,985` | — | — | — / — | — / — | — / — | — | N/A | — |
| **Aircraft** | **Ours (`canonical=False` ctrl)** | — | — | — | — / — | — / — | — / — | — / — | — | — |
| **Aircraft** | **Ours (`canonical=True`)** | — | — | — | — / — | — / — | — / — | — / — | — | — |
| **Cars** | Zero-Shot (`canonical=True`) | `0` | — | Ep 0 | — / — | N/A | `0.00` | `0 / 20` | N/A | — |
| **Cars** | `CLIP-Adapter` (`baselines.py`) | `663,554` | — | — | — / — | — / — | — / — | — | N/A | — |
| **Cars** | `Tip-Adapter-F` (`baselines.py`) | `8,474,113` | — | — | — / — | — / — | — / — | — | N/A | — |
| **Cars** | **Ours (`canonical=True`)** | — | — | — | — / — | — / — | — / — | — / — | — | — |

---

### Table B2: Backbone Scaling & Cross-VLM Family Generalization (`CUB-200-2011`, 32 Epochs, Locked $\mathcal{M}^*, \theta^*$)
*(**When to run:** Execute during Step B2 after Step B1 finishes. Code support for **OpenAI CLIP** (`[CLS]` token drop, frozen `visual_projection` `1024`$\rightarrow$`768`, `max_length=77`, and CLIP RGB normalization) is already wired into `data_cub.py`, `model.py`, and `baselines.py`—just set `model_id="openai/clip-vit-large-patch14-336", image_size=336` in `config.py`.)*

| Frozen VLM Backbone (Family) | Res & Grid | `vision` $\rightarrow$ `embed` | Frozen Params | Tapped Layers | Branch B Params | Peak VRAM | Zero-Shot `Top-1 / Top-5` | **Best `Test Top-1 / Top-5`** *(Ep)* | **Ep32 `Test Top-1 / Top-5`** | $\Delta$ Top-1 *(Best / Ep32)* | `ms/img` |
|---|---|---|---:|---|---:|---:|---|---|---|---|---|
| **`openai/clip-vit-large-patch14-336`** *(Softmax CLIP, `[CLS]`)* | `336` (`24×24`) | `1024` $\rightarrow$ `768` | `~304M` | `(16, 20, 24)` | `3.51M` | — | — / — | — / — | — / — | — / — | — |
| `google/siglip2-base-patch16-384` *(Sigmoid SigLIP 2, MAP)* | `384` (`24×24`) | `768` $\rightarrow$ `768` | `~86M` | `(8, 10, 12)` | `3.44M` | — | — / — | — / — | — / — | — / — | — |
| `google/siglip2-base-patch16-512` *(Sigmoid SigLIP 2, MAP)* | `512` (`32×32`) | `768` $\rightarrow$ `768` | `~86M` | `(8, 10, 12)` | `3.44M` | — | — / — | — / — | — / — | — / — | — |
| `google/siglip2-so400m-patch16-384` *(reuse winning Step A row)* | `384` (`24×24`) | `1152` $\rightarrow$ `1152` | `428.3M` | `(18, 23, 27)` | `3.94M` | — | — / — | — / — | — / — | — / — | — |
| `google/siglip2-so400m-patch16-512` *(reuse Table B1 CUB row)* | `512` (`32×32`) | `1152` $\rightarrow$ `1152` | `428.8M` | `(18, 23, 27)` | `3.94M` | — | — / — | — / — | — / — | — / — | — |

---

### Table B3: 3-Seed Reproducibility (`so400m-512`, 32 Epochs, `split_seed=0`)

| Dataset | Seed `42` *(Best / Ep32)* | Seed `43` *(Best / Ep32)* | Seed `44` *(Best / Ep32)* | **Mean $\pm$ Std (Best Ckpt)** | **Mean $\pm$ Std (Epoch 32)** |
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
- [ ] **Figure 3:** Accuracy vs. Trainable Parameters & Peak Training VRAM Pareto chart.
- [ ] **LaTeX Tables:** Export filled Tables A1–A3 and B1–B3 into the 5-section manuscript draft.
