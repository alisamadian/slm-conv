"""Central configuration for the SigLIP 2 / CLIP Dual-Stream FGVC experiments."""

from dataclasses import dataclass

# Official FGVC "Big Three" specifications.
DATASET_SPECS = {
    "cub200": {
        "display_name": "CUB-200-2011",
        "num_classes": 200,
        "num_train": 5994,
        "num_test": 5794,
        "crop_bottom_px": 0,
        "data_subdir": "CUB_200_2011",
        "drive_subdir": "siglip2_spatial_cub200",
    },
    "aircraft": {
        "display_name": "FGVC-Aircraft",
        "num_classes": 100,
        "num_train": 6667,  # official train (3,334) + val (3,333) = trainval (6,667)
        "num_test": 3333,
        "crop_bottom_px": 20,  # official 20px bottom copyright banner removal (Maji et al. 2013)
        "data_subdir": "FGVC_Aircraft",
        "drive_subdir": "siglip2_spatial_aircraft",
    },
    "cars": {
        "display_name": "Stanford Cars",
        "num_classes": 196,
        "num_train": 8144,
        "num_test": 8041,
        "crop_bottom_px": 0,
        "data_subdir": "Stanford_Cars",
        "drive_subdir": "siglip2_spatial_cars",
    },
}


def dataset_display_name(dataset: str) -> str:
    return DATASET_SPECS[dataset]["display_name"] if dataset in DATASET_SPECS else dataset


@dataclass
class Config:
    # Active benchmark: "cub200" | "aircraft" | "cars"
    dataset: str = "cub200"

    # Frozen Branch A (384px for Step A2 tuning, 512px for Step B Big Three, or CLIP ViT-L/14@336 in Step B2)
    model_id: str = "google/siglip2-so400m-patch16-384"
    image_size: int = 384
    embed_dim: int = 0    # auto-detected from loaded VLM backbone when <= 0 (768 / 1152 / 1536)
    num_classes: int = 0  # auto-filled from DATASET_SPECS[dataset] when <= 0

    # Paths (auto-derived per dataset when left empty so runs never overwrite each other)
    data_root: str = "/content/data"
    drive_root: str = "/content/drive/MyDrive"
    data_dir: str = ""
    drive_save_dir: str = ""

    # Data split: 10% stratified validation carved out of official train/trainval with a fixed
    # split_seed independent of `seed`, keeping the official test split 100% untouched.
    val_fraction: float = 0.1
    split_seed: int = 0

    # Locked Architecture M* (Multi-Layer 3-depth + 2-Scale Conv2d + CBAM + Scalar Hypersphere Fusion)
    branch_width: int = 256
    token_dropout: float = 0.15          # channel Dropout2d on frozen ViT patch maps before 1x1 stem
    branch_dropout: float = 0.4          # head dropout before linear projection
    multilayer_fusion: bool = True       # fuse 3 upper-third ViT depths (2L/3, 5L/6, L) via softmax weights
    use_cbam: bool = True                # Channel + 7x7 Spatial Attention in stem and residual blocks
    pyramid_scales: int = 2              # 2-scale spatial pyramid (HxW + H/2xW/2) with Avg+Max pooling
    alpha_init: float = 0.05             # > 0 breaks alpha=0 saddle point & eliminates random sign flips
    canonical_class_names: bool = True   # universal full <Parent/Make + Subtype/Species> names from metadata

    # Optimisation (train uses label_smoothing; val_loss checkpoint selection uses unsmoothed NLL = 0.0)
    batch_size: int = 32
    grad_accum_steps: int = 1
    epochs: int = 32
    lr_branch: float = 5e-5              # Run A2.1b (A2.0=3e-4, A2.1=1e-4, A2.2=6e-4 completed)
    lr_alpha: float = 2e-3
    lr_min: float = 1e-6                 # cosine floor (eta_min) for ALL param groups; A2.7 uses 1e-5 with lr_branch=1e-4
    weight_decay: float = 5e-2
    label_smoothing: float = 0.1

    # System
    num_workers: int = 2
    seed: int = 42
    run_baselines: bool = False          # set True when running 512px / CLIP baselines via evaluate.py

    def __post_init__(self) -> None:
        if self.dataset not in DATASET_SPECS:
            raise ValueError(f"Unknown dataset {self.dataset!r}; choose one of {tuple(DATASET_SPECS)}")
        if self.pyramid_scales not in (1, 2):
            raise ValueError(f"pyramid_scales must be 1 or 2, got {self.pyramid_scales!r}")
        if self.lr_min < 0.0 or self.lr_min >= min(self.lr_branch, self.lr_alpha):
            raise ValueError(f"lr_min must be in [0, min(lr_branch, lr_alpha)), got {self.lr_min!r}")
        if self.alpha_init <= 0.0:
            raise ValueError(f"alpha_init must be > 0, got {self.alpha_init!r}")
        if not 0.0 <= self.token_dropout < 1.0:
            raise ValueError(f"token_dropout must be in [0.0, 1.0), got {self.token_dropout!r}")
        if not 0.0 <= self.branch_dropout < 1.0:
            raise ValueError(f"branch_dropout must be in [0.0, 1.0), got {self.branch_dropout!r}")
        spec = DATASET_SPECS[self.dataset]
        if self.num_classes <= 0:
            self.num_classes = int(spec["num_classes"])
        if not self.data_dir:
            self.data_dir = f"{self.data_root}/{spec['data_subdir']}"
        if not self.drive_save_dir:
            self.drive_save_dir = f"{self.drive_root}/{spec['drive_subdir']}"


# Checkpoint format version & file names inside ``Config.drive_save_dir``.
ARCH_VERSION = "patch_pyramid_v4"
CHECKPOINT_LATEST = "checkpoint_latest.pt"
BEST_MODEL = "best_model.pt"
LAST_MODEL = "last_model.pt"
METRICS_CSV = "metrics.csv"
EVAL_SUMMARY = "eval_summary.txt"
BASELINES_SUMMARY = "baselines_summary.txt"
