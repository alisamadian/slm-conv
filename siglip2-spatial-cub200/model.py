"""Dual-Stream model: frozen SigLIP 2 (Branch A) + trainable spatial pyramid (Branch B)."""

import gc
import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from packaging import version
from transformers import AutoModel, AutoProcessor

from modules import SpatialPyramidBranch

BIRD_TEMPLATES = (
    "a photo of a {}, a type of bird.",
    "a close-up photo of a {} bird.",
    "a wildlife photograph of a {}.",
    "a clear photo of a {} perched outdoors.",
    "a detailed view of a {} showing its feathers and beak.",
    "an image of a {} in nature.",
    "a birdwatching photo of a {}.",
    "a {} bird.",
)


def _pooled(output) -> torch.Tensor:
    """Extract a pooled (B, D) embedding from a raw tensor or a HF ModelOutput."""
    if isinstance(output, torch.Tensor):
        return output
    pooled = getattr(output, "pooler_output", None)
    if pooled is not None:
        return pooled
    if isinstance(output, (tuple, list)) or hasattr(output, "to_tuple"):
        items = output.to_tuple() if hasattr(output, "to_tuple") else tuple(output)
        if len(items) > 1 and isinstance(items[1], torch.Tensor) and items[1].dim() == 2:
            return items[1]
        first = items[0]
        return first.mean(dim=1) if first.dim() == 3 else first
    raise TypeError(f"Cannot extract pooled features from {type(output)}")


class DualStreamSigLIP2(nn.Module):
    def __init__(self, model_id: str, class_names: List[str], embed_dim: int = 1152,
                 device: str = "cuda", precomputed_prototypes: Optional[torch.Tensor] = None):
        super().__init__()
        self.device = torch.device(device)
        self.use_cuda = self.device.type == "cuda"
        # FP16 on GPU (as designed); FP32 fallback on CPU where FP16 kernels are unsupported/slow.
        self.frozen_dtype = torch.float16 if self.use_cuda else torch.float32
        self.num_classes = len(class_names)

        # transformers >= 4.56 renamed `torch_dtype` -> `dtype`; older versions silently ignore `dtype`.
        dtype_kw = "dtype" if version.parse(transformers.__version__) >= version.parse("4.56.0") else "torch_dtype"
        full_model = AutoModel.from_pretrained(model_id, **{dtype_kw: self.frozen_dtype})
        full_model.eval()

        if precomputed_prototypes is None:
            processor = AutoProcessor.from_pretrained(model_id)
            full_model.to(self.device)
            prototypes = self._encode_prototypes(full_model, processor, class_names)
            del processor
        else:
            prototypes = precomputed_prototypes.detach().float()

        if prototypes.shape != (self.num_classes, embed_dim):
            raise ValueError(f"text_prototypes has shape {tuple(prototypes.shape)}, "
                             f"expected {(self.num_classes, embed_dim)}")
        self.register_buffer("text_prototypes", prototypes.to(self.device, torch.float32))

        # Keep only the frozen vision tower; drop the text tower to free VRAM.
        self.vision_model = full_model.vision_model.to(self.device, self.frozen_dtype)
        for p in self.vision_model.parameters():
            p.requires_grad_(False)
        self.vision_model.eval()
        del full_model
        gc.collect()
        if self.use_cuda:
            torch.cuda.empty_cache()

        # Trainable components (FP32).
        self.spatial_branch = SpatialPyramidBranch(embed_dim=embed_dim).to(self.device)
        self.alpha = nn.Parameter(torch.tensor(0.0, dtype=torch.float32, device=self.device))
        self.log_scale = nn.Parameter(torch.tensor(math.log(20.0), dtype=torch.float32, device=self.device))

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _encode_prototypes(self, full_model, processor, class_names: List[str]) -> torch.Tensor:
        prototypes = []
        for name in class_names:
            texts = [t.format(name).lower() for t in BIRD_TEMPLATES]
            inputs = processor(text=texts, padding="max_length", max_length=64,
                               truncation=True, return_tensors="pt")
            text_inputs = {k: v.to(self.device) for k, v in inputs.items()
                           if k in ("input_ids", "attention_mask")}
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.use_cuda):
                feats = _pooled(full_model.get_text_features(**text_inputs))
            feats = F.normalize(feats.float(), dim=-1)            # per-template L2
            prototypes.append(F.normalize(feats.mean(dim=0), dim=-1))  # class mean, L2
        return torch.stack(prototypes, dim=0).cpu()

    # ------------------------------------------------------------------ #
    def train(self, mode: bool = True):
        super().train(mode)
        self.vision_model.eval()  # frozen tower is always in eval mode
        return self

    def encode_base(self, pixel_values: torch.Tensor) -> torch.Tensor:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.use_cuda):
            out = self.vision_model(pixel_values=pixel_values.to(self.frozen_dtype))
            v_base = _pooled(out)
        return F.normalize(v_base.float(), dim=-1)

    def encode_spatial(self, pixel_values: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.use_cuda):
            v_spatial = self.spatial_branch(pixel_values)
        return F.normalize(v_spatial.float(), dim=-1)

    def logit_scale(self) -> torch.Tensor:
        return self.log_scale.clamp(math.log(5.0), math.log(60.0)).exp()

    def forward(self, pixel_values: torch.Tensor, force_zero_alpha: bool = False,
                v_base: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``v_base`` may be passed in pre-computed (frozen-feature cache for the fixed test set)."""
        v_base = self.encode_base(pixel_values) if v_base is None else F.normalize(v_base.float(), dim=-1)
        if force_zero_alpha:
            # alpha = 0 makes v_spatial irrelevant; skip Branch B (mathematically identical).
            v_final = F.normalize(v_base, dim=-1)
        else:
            v_spatial = self.encode_spatial(pixel_values)
            v_final = F.normalize(v_base + self.alpha * v_spatial, dim=-1)
        return self.logit_scale() * (v_final @ self.text_prototypes.T)

    # ------------------------------------------------------------------ #
    def trainable_parameters(self) -> List[nn.Parameter]:
        return list(self.spatial_branch.parameters()) + [self.alpha, self.log_scale]

    def get_trainable_state_dict(self) -> Dict[str, object]:
        """Lightweight state (CPU tensors) — never includes frozen SigLIP 2 weights."""
        return {
            "spatial_branch": {k: v.detach().cpu() for k, v in self.spatial_branch.state_dict().items()},
            "alpha": self.alpha.detach().cpu(),
            "log_scale": self.log_scale.detach().cpu(),
        }

    def load_trainable_state_dict(self, state: Dict[str, object]) -> None:
        self.spatial_branch.load_state_dict(state["spatial_branch"])
        with torch.no_grad():
            self.alpha.copy_(torch.as_tensor(state["alpha"], dtype=torch.float32))
            self.log_scale.copy_(torch.as_tensor(state["log_scale"], dtype=torch.float32))
