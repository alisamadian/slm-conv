"""Central configuration for the SigLIP 2 Dual-Stream CUB-200-2011 experiment."""

from dataclasses import dataclass


@dataclass
class Config:
    # Frozen Branch A (SigLIP 2)
    model_id: str = "google/siglip2-so400m-patch16-512"
    image_size: int = 512
    embed_dim: int = 1152
    num_classes: int = 200

    # Paths
    data_dir: str = "/content/data/CUB_200_2011"
    drive_save_dir: str = "/content/drive/MyDrive/siglip2_spatial_cub200"

    # Data split: CUB only ships train/test, so validation is carved out of the official
    # train set (stratified per class). split_seed is independent of `seed` so every run
    # (any training seed) uses the exact same validation images.
    val_fraction: float = 0.1  # ~3 images per class -> 600 val / 5,394 train
    split_seed: int = 0

    # Spatial Branch B (CoordConv + CBAM over frozen SigLIP 2 patch grid: 24x24 @ 384 / 32x32 @ 512)
    branch_width: int = 256
    token_dropout: float = 0.15
    branch_dropout: float = 0.4
    multilayer_fusion: bool = True   # fuse 3 ViT depths (e.g. layers 18, 23, 27) via learned softmax weights
    learn_prototypes: bool = False   # optional zero-init residual on text prototypes for ablations

    # Optimisation
    batch_size: int = 32
    grad_accum_steps: int = 1  # effective batch size 32
    epochs: int = 25
    lr_branch: float = 3e-4
    lr_alpha: float = 2e-3  # smooth residual growth for alpha and logit_scale
    lr_proto: float = 1e-4  # used only when learn_prototypes=True
    weight_decay: float = 5e-2
    label_smoothing: float = 0.1

    # System
    num_workers: int = 2
    seed: int = 42


# Checkpoint format version & file names inside ``Config.drive_save_dir``.
ARCH_VERSION = "patch_pyramid_v3"
CHECKPOINT_LATEST = "checkpoint_latest.pt"
BEST_MODEL = "best_model.pt"
LAST_MODEL = "last_model.pt"
METRICS_CSV = "metrics.csv"
EVAL_SUMMARY = "eval_summary.txt"
