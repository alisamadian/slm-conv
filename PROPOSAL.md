# Research Brief: Backprop-Free Spatial Adaptation of Frozen VLMs for FGVC

**Companion Experimental Tracker:** [`EXPERIMENTS.md`](./EXPERIMENTS.md) | **Codebase:** [`siglip2-spatial-cub200/`](./siglip2-spatial-cub200/)

---

## 1. Motivation & Core Method (`patch_pyramid_v4`)

* **Bottleneck in Frozen VLMs:** Contrastive VLMs (**CLIP**, **SigLIP 2**) collapse dense 2D patch grids (`24×24` at `384px`, `32×32` at `512px`) into one global vector `v_base`, losing local part geometry critical for **Fine-Grained Visual Classification (FGVC)**.
* **Bottleneck in Existing PEFT:** Full fine-tuning updates `400M+` weights and risks overfitting (`30–60` images/class). In-block adapters (`VPT`, `LoRA`, `ConvPass`, `DA-VPT+`, `DeAR`) train `< 1%` weights *inside* ViT blocks, still forcing full backpropagation through all Transformer layers.
* **Our Solution (`0.92%` Trainable, `0` Backbone Backprop):**
  1. **Frozen Branch A (`SigLIP 2`, auto-detected `768 / 1152 / 1536`-D):** Precomputes 8-template class prototypes $W_{\text{text}}$ once (then deletes the text tower). Extracts global `v_base` plus 2D patch grids from **3 relative ViT depths** $(2L/3, 5L/6, L)$ under `torch.no_grad()` FP16 (`< 9 GB` VRAM on a single free Colab T4).
  2. **Trainable Branch B (`3.94M` params on `So400m`):** Per-layer `LayerNorm` + learned softmax depth fusion $\rightarrow$ translation-equivariant `1×1 Conv2d` stem + `CBAM` (Channel & $7\times 7$ Spatial Attention) $\rightarrow$ 2-scale residual `Conv2d + CBAM` pyramid (`H×W` & `H/2×W/2`) $\rightarrow$ multi-scale `Avg+Max` pooling. *(Explicit `CoordConv` coordinates were pruned during ablation after pure `Conv2d` improved both validation NLL and test accuracy, since ViT tokens already carry 2D positional embeddings.)*
  3. **Gated Hypersphere Residual Fusion (Frozen Prototypes):**
     $$v_{\text{final}} = \text{Normalize}\!\left(v_{\text{base}} + g(x) \odot v_{\text{spatial}}\right), \qquad \text{logits} = s \cdot \left(v_{\text{final}}\, W_{\text{text}}^{\top}\right)$$
     Evaluated at exact $g = 0$ for the Zero-Shot baseline, and trained from $g_0 = 0.05$ (breaking the $\alpha=0$ zero-gradient saddle point and eliminating random sign flips), with systematic ablation across **Scalar $\alpha \in \mathbb{R}$**, **Per-Channel Vector $\boldsymbol{\alpha} \in \mathbb{R}^D$ (`LayerScale`)**, and **Image-Adaptive Dynamic MLP Gate $\alpha(x) \in \mathbb{R}_+$**.

---

## 2. Feasibility Results Across the FGVC "Big Three" (`512×512`, 25 Epochs)

Strict 3-way split (`10%` stratified validation held out from train with `split_seed=0`; official test set 100% untouched):

| Dataset | Classes | Frozen SigLIP 2 Zero-Shot | **Ours (`0.92%` params)** Best-Val / Final | Net Gain ($\Delta$ Top-1) | Learned ViT Depth Weights `[L18, L23, L27]` | Latency Overhead |
|---|---:|---:|---:|---:|---|---|
| **FGVC-Aircraft** | 100 | `61.42%` | **`92.95%`** / `92.68%` | **`+31.53 pts`** | `[0.231, 0.209, 0.559]` (`44.0%` mid-layers) | `+1.5 ms` (`+2.0%`) |
| **CUB-200-2011** | 200 | `79.19%` | **`91.25%`** / **`91.32%`** | **`+12.06` / `+12.13 pts`** | `[0.183, 0.362, 0.455]` (`54.5%` mid-layers) | `+1.8 ms` (`+2.1%`) |
| **Stanford Cars** | 196 | `95.59%` *(Top-5: `99.89%`)* | **`96.19%`** / **`96.29%`** | **`+0.61` / `+0.71 pts`** *(15.9% error cut)* | `[0.067, 0.304, 0.630]` (`37.1%` mid-layers) | `+1.7 ms` (`+2.1%`) |

**Key Finding:** Frozen VLM zero-shot accuracy depends on web caption specificity (high for commercial car trims, weak for bird species and bare aircraft model numbers), *yet frozen intermediate patch grids already contain the missing fine-grained geometry*. A `0.92%` spatial pyramid lifts **all three** domains into the **`91.3%–96.3%` full-finetuning SOTA tier** while automatically adapting its ViT depth weights per domain.

---

## 3. Positioning vs. Rival Literature (2022–2026) & Reading List

### A. Frozen-VLM Adapters (Direct Same-Backbone Baselines Run via `baselines.py`)
| Method & Venue | Paper | Mechanism | 2D Spatial Grid? | Backbone Backprop? |
|---|---|---|---|---|
| **SigLIP 2** *(2025)* | [arXiv:2502.14786](https://arxiv.org/abs/2502.14786) | Base VLM zero-shot (`alpha = 0`). | No (`v_base`) | **No** |
| **Linear Probe / `LP++`** *(CVPR 2024)* | [arXiv:2404.02285](https://arxiv.org/abs/2404.02285) | Linear / text-blended probe on `v_base`. | No (`1D`) | **No** |
| **`CLIP-Adapter` & `Wide-3.94M`** *(IJCV 2024)* | [arXiv:2110.04544](https://arxiv.org/abs/2110.04544) | 2-layer MLP residual on `v_base` (`0.66M` bottleneck + `3.94M` capacity-matched). | No (`1D`) | **No** |
| **`Tip-Adapter(-F)`** *(ECCV 2022)* | [arXiv:2111.03930](https://arxiv.org/abs/2111.03930) | Key-value training cache over `v_base`. | No (`1D`) | **No** |
| **`TaskRes`** *(CVPR 2023)* | [arXiv:2211.10277](https://arxiv.org/abs/2211.10277) | Residual $\Delta W$ on text prototypes *(tested in Run 3: `90.65%` vs. `91.04%`)*. | No | **No** |
| **`HOSO-Adapter`** *(arXiv 2026)* | [arXiv:2603.04341](https://arxiv.org/abs/2603.04341) | Hold-one-shot-out blending ratio tuning for CLIP adapters on `Cars` & `Aircraft`. | No (`1D`) | **No** |

### B. Recent ViT/VLM FGVC Rivals (2024–2026) & Reference Upper Bounds
| Method & Venue | Paper | Setting & Backbone Backprop | Reported FGVC Scores | Contrast with Ours |
|---|---|---|---|---|
| **`DeAR`** *(CVPR 2026)* | [arXiv:2603.01111](https://arxiv.org/abs/2603.01111) | Decomposes VLM attention head roles via Concept Entropy; **Yes** (ViT backprop) | 15-dataset VLM suite (`Cars`, `Aircraft`, `Pets`) | Modifies internal ViT attention masks; ours needs `0` ViT backprop. |
| **`CoAt-CBM`** *(arXiv 2026)* | [arXiv:2604.15748](https://arxiv.org/abs/2604.15748) | Concept-wise attention queries over frozen CLIP (`0` ViT backprop) | `CUB 89.13%` | Requires LLM concept sets; ours reaches `91.32%` (`+2.2%`) directly from patch grids. |
| **`ACTok`** *(ECCV 2026)* | [ECCV 2026](https://www.ecva.net/) | Learnable tokens distilling **multiple** teacher VFMs; **Yes** (full student training) | `CUB 90.8–94.4%` *(multi-teacher)* | Heavy multi-teacher distillation vs. our single frozen VLM + `0.92%` head. |
| **`DeCoDe`** *(ECCV 2026)* | [arXiv:2607.00125](https://arxiv.org/abs/2607.00125) | Pairwise generative MLLM (`Qwen3-VL`) comparison | `CUB 97.9%` *(few-shot MLLM)* | Multi-billion generative MLLM pairwise calls vs. single-pass `~40–84 ms` classifier. |
| **`DA-VPT+`** *(CVPR 2025)* | [arXiv:2505.23694](https://arxiv.org/abs/2505.23694) | `<1%` semantic visual prompts; **Yes** (full ViT backprop) | `CUB 90.8%` *(ViT-B/16 IN-21K)* | Entangled inside ViT blocks; no open-vocabulary text head. |
| **`ConvPass`** *(ECAI 2024)* | [arXiv:2207.07039](https://arxiv.org/abs/2207.07039) | `~0.4%` in-block `3×3` conv; **Yes** (full ViT backprop) | `CUB ~88.1%`, `Cars ~87.8%` *(ViT-B/16)* | Proves conv bias helps ViTs, but entangled in all ViT layers. |
| **`DTL`** *(AAAI 2024)* | [arXiv:2312.07856](https://arxiv.org/abs/2312.07856) | Disentangled low-rank linear side-network; **minimal** backprop | `CUB`, `Cars`, `Flowers` *(ViT-B/16)* | Validates memory-saving side-taps; lacks 2D `CoordConv+CBAM` & VLM fusion. |
| **`MP-FGVC`** *(AAAI 2024)* | [arXiv:2309.08912](https://arxiv.org/abs/2309.08912) | 2-stage CLIP vision+text prompts; **Yes** (multimodal backprop) | `CUB 91.8%` *(CLIP ViT-B/16)* | Needs 2-stage vision+text prompt tuning; ours is 1-stage visual-only. |
| **`TransFG` / `DCAL` / `CMAL`** *(Upper Bounds)* | [2103.07976](https://arxiv.org/abs/2103.07976) · [2205.02159](https://arxiv.org/abs/2205.02159) · [2111.13157](https://arxiv.org/abs/2111.13157) | **100% Unfrozen (`86M–300M+` params)** | `CUB 91.7–92.0%`, `Aircraft 93.3–94.7%`, `Cars 94.8–97.1%` | Ours beats `TransFG`/`DCAL` on Cars (`96.3%`) & approaches within `<1%` at `0.92%` params. |

**Top-6 Papers to Read First:** (1) [`DeAR` (CVPR 2026)](https://arxiv.org/abs/2603.01111), (2) [`ConvPass` (ECAI 2024)](https://arxiv.org/abs/2207.07039), (3) [`CLIP-Adapter`](https://arxiv.org/abs/2110.04544) & [`HOSO-Adapter` (2026)](https://arxiv.org/abs/2603.04341), (4) [`DTL` (AAAI 2024)](https://arxiv.org/abs/2312.07856), (5) [`MP-FGVC` (AAAI 2024)](https://arxiv.org/abs/2309.08912), (6) [`DA-VPT` (CVPR 2025)](https://arxiv.org/abs/2505.23694).

---

## 4. Reviewer-Proof Validation Roadmap (Tracked in [`EXPERIMENTS.md`](./EXPERIMENTS.md))

Uniform **32-epoch** schedule, selecting `best_model.pt` strictly by **unsmoothed validation NLL (`label_smoothing=0.0`)** while training with `label_smoothing=0.1`, reporting **Best `val_loss` Checkpoint**, **Final Epoch 32**, **Params**, **Peak VRAM**, and **Latency**:
1. **Step A (`CUB-200 @ 384px`):** (A1) **Component & Fusion Gate Ablations FIRST** (`CoordConv` **pruned in `A1.2`** [`91.15% / 91.28%`, `val_loss 0.4446`]; `CBAM` **retained in `A1.3`** [`+0.68 pts` Best]; `2-Scale` **retained in `A1.4`** [`+0.28 / +0.41 pts`]; **`K=3` layers `(18,23,27)` beat both `K=1` (`A1.5`: `90.32% / 90.47%`) AND `K=5` (`A1.9`: `91.08% / 90.97%`, where softmax autonomously suppressed mid-early layers `14,17` to `[0.031, 0.032]` and put `93.7%` weight on the upper third `(20,24,27)`)**; `1-Scalar Gate` **beat `Channel` (`A1.6`) & `Dynamic` (`A1.7`)**; `Frozen Prototypes` **beat `Learnable Prototypes` (`A1.8`)**; final A1 test: 2D Spatial Patch Masking `(B,1,H,W)` [`A1.10`]), (A2) **Hyperparameter Sensitivity Sweep** on locked $\mathcal{M}^*$, and (A3) **Same-Backbone Frozen-VLM Baselines — 100% COMPLETED (`so400m-384`):** `Zero-Shot 79.27%`, `Tip-Adapter 83.78%`, `Tip-Adapter-F (6.21M) 84.48%/88.19%`, `CLIP-Adapter-Wide (3.94M capacity-matched) 86.68%/87.81%`, `TaskRes 87.18%/87.75%`, `Linear Probe 87.87%`, `CLIP-Adapter (0.66M) 87.45%/88.42%` vs. **`Ours 91.15% / 91.28%`** (**`+3.47 to +4.47 pts` over capacity-matched 3.94M `CLIP-Adapter-Wide`**).
2. **Step B (`512px` Big Three, Cross-VLM CLIP & Scaling, Seeds):** Final 32-epoch runs on `CUB-200`, `FGVC-Aircraft`, and `Stanford Cars` + `baselines.py` comparisons (Table B1), **Cross-VLM & Backbone Scaling** (**`OpenAI CLIP ViT-L/14@336`** `[CLS]`-pooled softmax VLM + **`SigLIP 2 Base`** vs. **`SigLIP 2 So400m`**, Table B2), and 3-seed `Mean ± Std` (Table B3).
3. **Step C (Paper Figures):** `CBAM` $32\times 32$ spatial attention heatmaps, cross-domain ViT layer-weight chart, and accuracy-vs-VRAM/parameter Pareto plot.
