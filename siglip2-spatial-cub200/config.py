"""Central configuration for the SigLIP 2 Dual-Stream CUB-200-2011 experiment."""

from dataclasses import dataclass


@dataclass
class Config:
    # Frozen Branch A (SigLIP 2)
    model_id: str = "google/siglip2-so400m-patch16-384"
    image_size: int = 384
    embed_dim: int = 1152
    num_classes: int = 200

    # Paths
    data_dir: str = "/content/data/CUB_200_2011"
    drive_save_dir: str = "/content/drive/MyDrive/siglip2_spatial_cub200"

    # Optimisation
    batch_size: int = 32
    grad_accum_steps: int = 1  # effective batch size 32 (same as 16 x 2; better BatchNorm statistics)
    epochs: int = 20
    lr_branch: float = 3e-4
    lr_alpha: float = 1e-2
    weight_decay: float = 1e-2
    label_smoothing: float = 0.1

    # System
    num_workers: int = 2
    seed: int = 42


# File names inside ``Config.drive_save_dir``.
CHECKPOINT_LATEST = "checkpoint_latest.pt"
BEST_MODEL = "best_model.pt"
METRICS_CSV = "metrics.csv"
