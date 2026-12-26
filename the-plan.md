Copy and paste the entire block below into Antigravity to generate all 8 files in one pass with all architectural, VRAM, and Drive-resume guardrails enforced.

```markdown
You are building a clean, production-grade PyTorch research repository for fine-grained bird classification on CUB-200-2011 designed to run on **Google Colab Free (NVIDIA T4, 15 GB VRAM)** with seamless **cross-account Google Drive checkpoint auto-resume**.

Create the complete project directory `siglip2-spatial-cub200/` containing all 8 files below. Implement every file completely—no placeholders, no `TODO`s, and no skipped functions.

### Strict Architectural & Engineering Constraints
1. **No extra complexity:** Do NOT add Cross-Attention, multi-run ablation loops, or extra vision backbones. Implement the single unified Dual-Stream model below.
2. **Frozen Branch A:** Use `google/siglip2-so400m-patch16-384` (384×384 input, 576 patch tokens, native 1152-dim embeddings). Precompute the `(200, 1152)` text prototypes once on startup, then `del` the text model and call `torch.cuda.empty_cache()` to save ~1.5 GB VRAM. Keep `vision_model` permanently frozen (`requires_grad=False`, FP16) and override `train(mode=True)` so `self.vision_model.eval()` always remains locked.
3. **Never save frozen weights in checkpoints:** `checkpoint_latest.pt` and `best_model.pt` must ONLY store the lightweight trainable state (~18–45 MB: `spatial_branch`, `alpha`, `log_scale`, plus optimizer/scheduler/scaler/epoch metadata for training checkpoints and `text_prototypes` for `best_model.pt`).
4. **Atomic Cross-Account Auto-Resume:** Write checkpoints to `<path>.tmp` and call `os.replace()` so Colab disconnects never corrupt Drive files. On startup, `train.py` must check `drive_save_dir/checkpoint_latest.pt` first; if it exists, restore full state and continue from `epoch + 1` until `epochs` (exiting cleanly if already finished).
5. **FP32 Stability for Fusion & Logits:** Run Branch A under `torch.no_grad()` + `torch.amp.autocast("cuda", dtype=torch.float16)` and Branch B under AMP FP16, but cast both `v_base` and `v_spatial` to `.float()` (FP32) before L2 normalization, residual fusion, and cosine logits.
6. **Transformers Output Safety:** When calling `get_text_features(...)` or `vision_model(...)`, safely handle both raw tensors and `BaseModelOutputWithPooling` objects (extract `.pooler_output` if present, otherwise tensor/index fallback).

---

### Exact Project Structure & File Specifications

```text
siglip2-spatial-cub200/
├── requirements.txt
├── config.py
├── data_cub.py
├── modules.py
├── model.py
├── train.py
├── evaluate.py
└── run_colab.ipynb

```

#### 1. `requirements.txt`

Pin minimum versions:

* `torch>=2.3.0`
* `torchvision>=0.18.0`
* `transformers>=4.49.0`
* `accelerate>=0.34.0`
* `Pillow>=10.0.0`
* `tqdm>=4.66.0`
* `numpy>=1.26.0`

#### 2. `config.py`

Define a `@dataclass` `Config` with:

* `model_id: str = "google/siglip2-so400m-patch16-384"`
* `image_size: int = 384`
* `embed_dim: int = 1152`
* `num_classes: int = 200`
* `data_dir: str = "/content/data/CUB_200_2011"`
* `drive_save_dir: str = "/content/drive/MyDrive/siglip2_spatial_cub200"`
* `batch_size: int = 16`
* `grad_accum_steps: int = 2` (effective batch size 32)
* `epochs: int = 20`
* `lr_branch: float = 3e-4`
* `lr_alpha: float = 1e-2`
* `weight_decay: float = 1e-2`
* `label_smoothing: float = 0.1`
* `num_workers: int = 2`
* `seed: int = 42`

#### 3. `data_cub.py`

* `ensure_cub200(data_dir)`: Skip if `<data_dir>/images.txt` exists. Otherwise stream-download `https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz` with a progress bar to the parent directory of `data_dir`, extract safely, and delete the `.tgz` archive.
* `load_cub_class_names(data_dir)`: Parse `classes.txt` into an ordered list of 200 clean lowercase strings (e.g., `"001.Black_footed_Albatross"` -> `"black footed albatross"`).
* `CUB200Dataset(Dataset)`: Parse `images.txt`, `image_class_labels.txt` (0-indexed `0..199`), and `train_test_split.txt` (`1` = 5,994 train, `0` = 5,794 test). Convert images to `"RGB"`.
* Transforms (exact SigLIP 2 normalization `mean=(0.5, 0.5, 0.5)`, `std=(0.5, 0.5, 0.5)`):
* Train: `RandomResizedCrop(384, scale=(0.75, 1.0))` -> `RandomHorizontalFlip(0.5)` -> `ToTensor()` -> `Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))` (no aggressive color jitter).
* Test: `Resize((384, 384))` -> `ToTensor()` -> `Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))`.



#### 4. `modules.py`

Implement:

* `CoordConv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False)`: Appends 3 normalized coordinate channels (`xx` in `[-1, 1]`, `yy` in `[-1, 1]`, `rr = sqrt(xx^2 + yy^2)`) on `x.device` and `x.dtype` before `nn.Conv2d(in_channels + 3, out_channels, ...)`.
* `CBAM(channels, reduction=16, spatial_kernel=7)`: Shared-MLP Channel Attention (AvgPool + MaxPool -> Conv1x1 -> ReLU -> Conv1x1 -> Sigmoid) followed by Spatial Attention (channel mean + max -> Conv7x7 -> Sigmoid).
* `CoordConvBlock(in_ch, out_ch, stride=2)`: Residual block with `CoordConv2d(in_ch, out_ch, 3, stride=stride, padding=1)` -> `BN` -> `GELU` -> `CoordConv2d(out_ch, out_ch, 3, stride=1, padding=1)` -> `BN` -> `CBAM(out_ch)` + skip projection (`1x1 Conv + BN` when stride != 1 or channels change) -> `GELU`.
* `SpatialPyramidBranch(embed_dim=1152)`:
* Stage 1 Stem: `CoordConv2d(3, 64, 7, stride=2, padding=3)` -> `BN` -> `GELU` -> `CBAM(64)` -> `MaxPool2d(3, stride=2, padding=1)` -> `(B, 64, 96, 96)`.
* Stage 2: `CoordConvBlock(64, 128, stride=2)` -> `(B, 128, 48, 48)`.
* Stage 3: `CoordConvBlock(128, 256, stride=2)` -> `(B, 256, 24, 24)`.
* Stage 4: `CoordConvBlock(256, 512, stride=2)` -> `(B, 512, 12, 12)`.
* Head: Concatenate `AdaptiveAvgPool2d(1)` and `AdaptiveMaxPool2d(1)` (`1024-dim`) -> `LayerNorm(1024)` -> `Dropout(0.2)` -> `Linear(1024, embed_dim)` -> `F.normalize(..., dim=-1)`.



#### 5. `model.py`

Implement `DualStreamSigLIP2(nn.Module)`:

* `__init__(self, model_id, class_names, embed_dim=1152, device="cuda", precomputed_prototypes=None)`:
* Load `AutoModel.from_pretrained(model_id, torch_dtype=torch.float16)` and `AutoProcessor.from_pretrained(model_id)`.
* If `precomputed_prototypes` is `None`, build 8 lowercase bird templates per class (`"a photo of a {}, a type of bird."`, `"a close-up photo of a {} bird."`, `"a wildlife photograph of a {}."`, `"a clear photo of a {} perched outdoors."`, `"a detailed view of a {} showing its feathers and beak."`, `"an image of a {} in nature."`, `"a birdwatching photo of a {}."`, `"a {} bird."`), encode with `padding="max_length", max_length=64, truncation=True`, L2-normalize each template, average per class, L2-normalize again, and store as FP32 buffer `text_prototypes` of shape `(200, 1152)`.
* Keep only `self.vision_model = full_model.vision_model`, freeze all its params, delete `full_model` and `processor`, and clear CUDA cache.
* Initialize `self.spatial_branch = SpatialPyramidBranch(embed_dim=embed_dim)` (FP32), `self.alpha = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))`, and `self.log_scale = nn.Parameter(torch.tensor(math.log(20.0), dtype=torch.float32))`.


* `forward(self, pixel_values, force_zero_alpha=False)`:
* Extract frozen `v_base` (cast to FP32 and L2-normalized).
* Extract trainable `v_spatial` (cast to FP32 and L2-normalized).
* `alpha = 0.0 if force_zero_alpha else self.alpha`
* `v_final = F.normalize(v_base + alpha * v_spatial, dim=-1)`
* `scale = self.log_scale.clamp(math.log(5.0), math.log(60.0)).exp()`
* Return `scale * (v_final @ self.text_prototypes.T)`.


* Include clean helper methods `get_trainable_state_dict()` and `load_trainable_state_dict(state)` so checkpoints never include frozen SigLIP 2 weights.

#### 6. `train.py`

* Set deterministic seeds (`torch`, `numpy`, `random`).
* Call `ensure_cub200(cfg.data_dir)` and build train/test DataLoaders (`pin_memory=True`).
* Create `cfg.drive_save_dir` if missing.
* Two `AdamW` param groups: `spatial_branch.parameters()` (`lr=cfg.lr_branch, weight_decay=cfg.weight_decay`) and `[model.alpha, model.log_scale]` (`lr=cfg.lr_alpha, weight_decay=0.0`).
* `CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-6)` and `nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)`.
* Auto-resume logic:
* If `checkpoint_latest.pt` exists: restore model trainable state, optimizer, scheduler, `GradScaler`, `start_epoch = ckpt["epoch"] + 1`, and `best_top1`. Print clear resume banner; exit cleanly if `start_epoch > cfg.epochs`.
* If starting fresh: run **Epoch 0 Baseline Evaluation** (`alpha=0.0`) on all 5,794 test images and log it to console + `metrics.csv`.


* Training loop: gradient accumulation (`grad_accum_steps=2`), AMP `GradScaler`, `clip_grad_norm_(trainable_params, 1.0)`, evaluate Top-1 & Top-5 after each epoch, append to `metrics.csv`, atomically save `checkpoint_latest.pt`, and atomically save `best_model.pt` whenever `test_top1 > best_top1`.

#### 7. `evaluate.py`

* Load frozen SigLIP 2 vision tower + `cfg.drive_save_dir/best_model.pt`.
* Evaluate all 5,794 official CUB-200-2011 test images twice:
1. Frozen SigLIP 2 Baseline (`force_zero_alpha=True`)
2. Trained Dual-Stream Model (`best_model.pt` `alpha`)


* Print a clean summary table showing: Baseline Top-1/Top-5, Dual-Stream Top-1/Top-5, Net Top-1 Gain (Δ%), learned `alpha`, learned logit `scale`, trainable vs. total parameter counts, and average GPU latency (ms/image) with CUDA sync.

#### 8. `run_colab.ipynb`

Generate a valid nbformat v4 Jupyter notebook with exactly 4 clean cells:

1. Mount Google Drive (`from google.colab import drive; drive.mount('/content/drive')`) and install `requirements.txt`.
2. Verify GPU (`nvidia-smi`), PyTorch/CUDA versions, and check whether `/content/drive/MyDrive/siglip2_spatial_cub200/checkpoint_latest.pt` already exists.
3. Run `!python train.py` (trains or auto-resumes automatically).
4. Run `!python evaluate.py` to print final benchmark comparison.

---

### Verification Before Finishing

After generating all files, run a quick static check across every file to verify:

* All imports match across modules (`config.py`, `data_cub.py`, `modules.py`, `model.py`, `train.py`, `evaluate.py`).
* `run_colab.ipynb` is valid JSON.
* No checkpoint call serializes `model.vision_model`.
* `alpha` is strictly initialized to `0.0` and `CoordConv2d` creates coordinate tensors dynamically on `x.device` and `x.dtype`.

