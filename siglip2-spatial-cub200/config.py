"""Central configuration for the SigLIP 2 Dual-Stream FGVC Big Three experiments."""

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

VALID_FUSION_MODES = ("scalar", "channel", "dynamic")


def dataset_display_name(dataset: str) -> str:
    return DATASET_SPECS[dataset]["display_name"] if dataset in DATASET_SPECS else dataset


@dataclass
class Config:
    # Active benchmark: "cub200" | "aircraft" | "cars"  (currently set to Run A1.0 anchor)
    dataset: str = "cub200"

    # Frozen Branch A (SigLIP 2: 384px for Step A ablations/sweep, 512px for Step B Big Three)
    model_id: str = "google/siglip2-so400m-patch16-384"
    image_size: int = 384
    embed_dim: int = 0    # auto-detected from loaded SigLIP 2 backbone when <= 0 (768/1152/1536)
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

    # Spatial Branch B & Fusion Ablation Switches (set to final Table A1 Run A1.10: spatial_token_drop=True on K=3)
    branch_width: int = 256
    token_dropout: float = 0.15
    spatial_token_drop: bool = True      # A1.10 ablation: 2D spatial patch mask (B,1,H,W) vs channel Dropout2d (B,C,1,1)
    branch_dropout: float = 0.4
    multilayer_fusion: bool = True       # retained after A1.5 (+0.83 / +0.81 pts over single-layer 90.32/90.47)
    num_fusion_layers: int = 3           # locked 3 (18, 23, 27) after A1.9: beat 5-layer (91.08/90.97, val_loss 0.4582)
    use_coordconv: bool = False          # pruned after A1.2: pure Conv2d beat CoordConv (val_loss 0.4446 vs 0.4752)
    use_cbam: bool = True                # retained after A1.3: CBAM gained +0.68 pts on best val_loss ckpt (91.15 vs 90.47)
    pyramid_scales: int = 2              # retained after A1.4: 2-scale beat single-scale by +0.28 / +0.41 pts (91.15/91.28 vs 90.87)
    fusion_mode: str = "scalar"          # locked after A1.6 & A1.7: 1-scalar beat channel (90.87/90.65) & dynamic (91.09/91.09)
    alpha_init: float = 0.05             # > 0 breaks the alpha=0 saddle point & prevents random sign flips
    canonical_class_names: bool = True   # universal full <Parent/Make + Subtype/Species> names from metadata
    learn_prototypes: bool = False       # locked False after A1.8: frozen protos beat learnable (91.15/91.28 vs 90.94/91.09)

    # Optimisation (held identical across datasets; val_loss always uses unsmoothed NLL = 0.0)
    batch_size: int = 32
    grad_accum_steps: int = 1  # effective batch size 32
    epochs: int = 32
    lr_branch: float = 3e-4
    lr_alpha: float = 2e-3  # smooth residual growth for alpha/gate, logit_scale, and layer weights
    lr_proto: float = 1e-4  # used only when learn_prototypes=True
    weight_decay: float = 5e-2
    label_smoothing: float = 0.1

    # System
    num_workers: int = 2
    seed: int = 42
    run_baselines: bool = False          # Table A3 (384px, all 8 rows incl. Wide-3.94M) 100% done; flip True at 512px

    def __post_init__(self) -> None:
        if self.dataset not in DATASET_SPECS:
            raise ValueError(f"Unknown dataset {self.dataset!r}; choose one of {tuple(DATASET_SPECS)}")
        if self.pyramid_scales not in (1, 2):
            raise ValueError(f"pyramid_scales must be 1 or 2, got {self.pyramid_scales!r}")
        if self.num_fusion_layers < 2:
            raise ValueError(f"num_fusion_layers must be >= 2 (use multilayer_fusion=False for 1 layer), got {self.num_fusion_layers!r}")
        if self.fusion_mode not in VALID_FUSION_MODES:
            raise ValueError(f"fusion_mode must be one of {VALID_FUSION_MODES}, got {self.fusion_mode!r}")
        if self.alpha_init <= 0.0:
            raise ValueError(f"alpha_init must be > 0 to avoid the alpha=0 zero-gradient saddle, got {self.alpha_init!r}")
        if not 0.0 <= self.token_dropout < 1.0:
            raise ValueError(f"token_dropout must be in [0.0, 1.0), got {self.token_dropout!r}")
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
