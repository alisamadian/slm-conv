# Experimental Log & Fillable Benchmark Tables (`patch_pyramid_v4`)

**Companion Professor Brief & Literature Review:** [`PROPOSAL.md`](./PROPOSAL.md)

**Locked Reviewer-Proof Protocol (`patch_pyramid_v4`):**
* **Splits (`split_seed = 0`, 0 overlap):** `10%` stratified `val` held out from official `train`/`trainval`; official `test` untouched until `evaluate.py` / `baselines.py`.
* **Loss & Schedule:** Uniform **32 epochs**, `AdamW`, `CosineAnnealingLR(eta_min=1e-6)`, `batch_size=32`, **train** `label_smoothing=0.1`, **validation selection** `label_smoothing=0.0` (unsmoothed true NLL), `alpha_init=0.05` (exact `0.0` for Zero-Shot), `cudnn.deterministic=True`.
* **Recorded Every Run (printed in `eval_summary.txt`):** **Best `val_loss` Ckpt** + **Final Epoch 32** + **Peak VRAM (GB)** + **Latency (`ms/img`)**.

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
*Default HPs: `lr_branch=3e-4`, `width=256`, `wd=5e-2`, `drop=0.15/0.40`, `alpha_init=0.05`. **Pruning/Selection Rule:** Lock the winning architecture & fusion gate $\mathcal{M}^*$ strictly by lowest unsmoothed `Val Loss` before running Table A2.*

| ID | Variant (`config.py` 1-Line Switch vs. `A1.0`) | 3-Layer | `CoordConv` | `CBAM` | 2-Scale | Fusion Mode | Frozen Proto | Params | Peak VRAM | Best Ep | `Val Loss` $\downarrow$ | `Val Top-1` | **Best `Test Top-1 / Top-5`** | **Ep32 `Test Top-1 / Top-5`** | $\Delta$ vs. `A1.0` *(Best / Ep32)* |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|---|---|---|
| `A1.0` | **Full Anchor** *(current `config.py` default)* | ✓ | ✓ | ✓ | ✓ | `scalar` | ✓ | `3,965,867` | `4.68 GB` | `32` | `0.4752` | `90.00` | **`91.11` / `98.36`** | **`91.11` / `98.36`** | `0.00` / `0.00` *(+11.84 vs ZS)* |
| `A1.1` | `multilayer_fusion = False` *(Layer 27 only)* | ✗ | ✓ | ✓ | ✓ | `scalar` | ✓ | `3,958,952` | — | — | — | — | — / — | — / — | — / — |
| `A1.2` | `use_coordconv = False` *(Std `Conv2d`)* | ✓ | ✗ | ✓ | ✓ | `scalar` | ✓ | `3,937,451` | — | — | — | — | — / — | — / — | — / — |
| `A1.3` | `use_cbam = False` *(No Channel/Spatial Attn)* | ✓ | ✓ | ✗ | ✓ | `scalar` | ✓ | `3,940,997` | — | — | — | — | — / — | — / — | — / — |
| `A1.4` | `pyramid_scales = 1` *(Single `24×24` scale)* | ✓ | ✓ | ✓ | ✗ | `scalar` | ✓ | `3,899,819` | — | — | — | — | — / — | — / — | — / — |
| `A1.5` | `use_coordconv = False, use_cbam = False` | ✓ | ✗ | ✗ | ✓ | `scalar` | ✓ | `3,912,581` | — | — | — | — | — / — | — / — | — / — |
| `A1.6` | `fusion_mode = "channel"` *(LayerScale $\mathbb{R}^{1152}$)* | ✓ | ✓ | ✓ | ✓ | `channel` | ✓ | `3,967,018` | — | — | — | — | — / — | — / — | — / — |
| `A1.7` | `fusion_mode = "dynamic"` *(Per-image MLP $\alpha(x)$)* | ✓ | ✓ | ✓ | ✓ | `dynamic` | ✓ | `4,113,580` | — | — | — | — | — / — | — / — | — / — |
| `A1.8` | `learn_prototypes = True` *(Classifier residual)* | ✓ | ✓ | ✓ | ✓ | `scalar` | ✗ | `4,196,267` | — | — | — | — | — / — | — / — | — / — |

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

### Table A3: Same-Backbone Frozen VLM Baselines (`CUB-200 @ 384×384`, Frozen `so400m-384`, 32 Epochs)
*(Run all 6 baselines `A3.1–A3.6` in one ~7-min pass by setting `RUN_BASELINES = True` in Notebook Cell 5 or `!python baselines.py`.)*

| ID | Method | Input Features | Trainable Params | Val Selection (`Val Loss`) | **Best `Test Top-1 / Top-5`** | **Ep32 `Test Top-1 / Top-5`** | $\Delta$ vs. Zero-Shot *(Best / Ep32)* | Head Overhead |
|---|---|---|---:|---|---|---|---|---|
| `A3.1` | Zero-Shot SigLIP 2 | `v_base` | `0` | Ep 0 | `79.27` / `96.70` | N/A | `0.00` | `0.000 ms` |
| `A3.2` | Linear Probe | `v_base` | `230,600` | — | — / — | — / — | — / — | — |
| `A3.3` | `TaskRes` (CVPR 2023) | `v_base` | `230,401` | — | — / — | — / — | — / — | — |
| `A3.4` | `CLIP-Adapter` (IJCV 2024) | `v_base` | `663,554` | — | — / — | — / — | — / — | — |
| `A3.5` | `Tip-Adapter` (ECCV 2022) | `v_base` | `0` *(cache)* | — | — / — | N/A | — | — |
| `A3.6` | `Tip-Adapter-F` (ECCV 2022) | `v_base` | `6,213,889` | — | — / — | — / — | — / — | — |
| `A3.7` | **Ours ($\mathcal{M}^*, \theta^*$)** | `v_base` + 3-layer `24×24` | — | — | — / — | — / — | — / — | — |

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

### Table B2: Backbone Scaling (`CUB-200-2011`, 32 Epochs, Locked $\mathcal{M}^*, \theta^*$, Auto-Detected `embed_dim`)

| Frozen SigLIP 2 Backbone | Res & Grid | Auto `embed_dim` | Frozen Params | Tapped Layers | Branch B Params | Peak VRAM | Zero-Shot `Top-1 / Top-5` | **Best `Test Top-1 / Top-5`** *(Ep)* | **Ep32 `Test Top-1 / Top-5`** | $\Delta$ Top-1 *(Best / Ep32)* | `ms/img` |
|---|---|---:|---:|---|---:|---:|---|---|---|---|---|
| `google/siglip2-base-patch16-384` | `384` (`24×24`) | `768` | `~86M` | `(8, 10, 12)` | `~3.27M` | — | — / — | — / — | — / — | — / — | — |
| `google/siglip2-base-patch16-512` | `512` (`32×32`) | `768` | `~86M` | `(8, 10, 12)` | `~3.27M` | — | — / — | — / — | — / — | — / — | — |
| `google/siglip2-so400m-patch16-384` | `384` (`24×24`) | `1152` | `428.3M` | `(18, 23, 27)` | `3.97M` | — | — / — | — / — | — / — | — / — | — |
| `google/siglip2-so400m-patch16-512` | `512` (`32×32`) | `1152` | `428.8M` | `(18, 23, 27)` | `3.97M` | — | — / — | — / — | — / — | — / — | — |
| `google/siglip2-giant-opt-patch16-384` *(opt)* | `384` (`24×24`) | `1536` | `~1.0B` | `(27, 33, 40)` | `~4.66M` | — | — / — | — / — | — / — | — / — | — |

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
