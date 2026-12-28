"""Dual-Stream model: frozen SigLIP 2 (Branch A) + trainable multi-layer patch-grid spatial pyramid (Branch B)."""

import gc
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from packaging import version
from transformers import AutoModel, AutoProcessor

from modules import SpatialPyramidBranch

PROMPT_TEMPLATES: Dict[str, Tuple[str, ...]] = {
    "cub200": (
        "a photo of a {}, a type of bird.",
        "a close-up photo of a {} bird.",
        "a wildlife photograph of a {}.",
        "a clear photo of a {} perched outdoors.",
        "a detailed view of a {} showing its feathers and beak.",
        "an image of a {} in nature.",
        "a birdwatching photo of a {}.",
        "a {} bird.",
    ),
    "aircraft": (
        "a photo of a {}, a type of aircraft.",
        "a close-up photo of a {} aircraft.",
        "an aviation photograph of a {}.",
        "a clear photo of a {} airplane.",
        "a detailed view of a {} showing its wings, engines, and tail.",
        "an image of a {} in flight or on a runway.",
        "a plane spotting photo of a {}.",
        "a {} aircraft.",
    ),
    "cars": (
        "a photo of a {}, a type of car.",
        "a close-up photo of a {} car.",
        "an automotive photograph of a {}.",
        "a clear photo of a {} parked outdoors.",
        "a detailed view of a {} showing its grille, headlights, and body.",
        "an image of a {} on the road.",
        "a dealership photo of a {}.",
        "a {} car.",
    ),
}

# Backward-compatible alias.
BIRD_TEMPLATES = PROMPT_TEMPLATES["cub200"]

ZERO_SHOT_SCALE = 20.0


def _select_layer_indices(num_hidden_layers: int, multilayer: bool) -> Tuple[int, ...]:
    """Return 1-indexed Transformer layer numbers to tap (e.g. (18, 23, 27) for 27-layer So400m)."""
    if not multilayer or num_hidden_layers < 3:
        return (num_hidden_layers,)
    l3 = num_hidden_layers
    l2 = max(1, min(l3 - 1, (5 * num_hidden_layers + 3) // 6))
    l1 = max(1, min(l2 - 1, (2 * num_hidden_layers + 1) // 3))
    return (l1, l2, l3)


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


def _tokens_to_grid(tokens: torch.Tensor) -> torch.Tensor:
    """Reshape 3D ViT patch tokens ``(B, N, C)`` into a 2D map ``(B, C, H, W)``."""
    if tokens is None or tokens.dim() != 3:
        raise TypeError(f"Expected 3D patch tokens, got {type(tokens)}")
    b, n, c = tokens.shape
    hw = int(math.isqrt(n))
    if hw * hw == n:
        grid = tokens
    elif hw * hw + 1 == n:
        grid = tokens[:, 1:, :]  # defensive CLS-token drop
    else:
        raise ValueError(f"Cannot reshape {n} vision tokens into a square 2D patch grid")
    return grid.transpose(1, 2).contiguous().view(b, c, hw, hw)


def _extract_vision_outputs(
    output, layer_indices: Optional[Tuple[int, ...]] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract ``(pooled (B, D), patch_grid (B, C, H, W) or (B, K, C, H, W))``."""
    pooled = _pooled(output)
    last_tokens = getattr(output, "last_hidden_state", None)
    if last_tokens is None:
        if isinstance(output, (tuple, list)) or hasattr(output, "to_tuple"):
            items = output.to_tuple() if hasattr(output, "to_tuple") else tuple(output)
            last_tokens = next((t for t in items if isinstance(t, torch.Tensor) and t.dim() == 3), None)
        elif isinstance(output, torch.Tensor) and output.dim() == 3:
            last_tokens = output
    if last_tokens is None or last_tokens.dim() != 3:
        raise TypeError(f"Cannot extract 3D patch tokens from {type(output)}")

    if layer_indices is None or len(layer_indices) <= 1:
        return pooled, _tokens_to_grid(last_tokens)

    hs = getattr(output, "hidden_states", None)
    if hs is None:
        raise RuntimeError("multilayer_fusion requires output.hidden_states, but vision_model did not return them")
    total_layers = len(hs) - 1
    grids = []
    for idx in layer_indices:
        if idx < 0 or idx > total_layers:
            raise IndexError(f"Layer index {idx} out of range for vision model with {total_layers} layers")
        tok = last_tokens if idx == total_layers else hs[idx]
        grids.append(_tokens_to_grid(tok))
    return pooled, torch.stack(grids, dim=1)


class DualStreamSigLIP2(nn.Module):
    def __init__(self, model_id: str, class_names: List[str], embed_dim: int = 1152,
                 device: str = "cuda", precomputed_prototypes: Optional[torch.Tensor] = None,
                 branch_width: int = 256, token_dropout: float = 0.15,
                 branch_dropout: float = 0.4, multilayer_fusion: bool = True,
                 learn_prototypes: bool = False, dataset: str = "cub200"):
        super().__init__()
        if dataset not in PROMPT_TEMPLATES:
            raise ValueError(f"Unknown dataset {dataset!r}; expected one of {tuple(PROMPT_TEMPLATES)}")
        self.device = torch.device(device)
        self.use_cuda = self.device.type == "cuda"
        # FP16 on GPU (as designed); FP32 fallback on CPU where FP16 kernels are unsupported/slow.
        self.frozen_dtype = torch.float16 if self.use_cuda else torch.float32
        self.num_classes = len(class_names)
        self.embed_dim = embed_dim
        self.dataset = dataset
        self.multilayer_fusion = multilayer_fusion
        self.learn_prototypes = learn_prototypes

        # transformers >= 4.56 renamed `torch_dtype` -> `dtype`; older versions silently ignore `dtype`.
        dtype_kw = "dtype" if version.parse(transformers.__version__) >= version.parse("4.56.0") else "torch_dtype"
        full_model = AutoModel.from_pretrained(
            model_id, low_cpu_mem_usage=True, **{dtype_kw: self.frozen_dtype}
        )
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

        # Trainable components (FP32) operating over frozen SigLIP 2 patch tokens.
        v_cfg = getattr(self.vision_model, "config", None)
        self.vision_dim = int(getattr(v_cfg, "hidden_size", embed_dim))
        num_hidden_layers = int(getattr(v_cfg, "num_hidden_layers", 27))
        self.selected_layers = _select_layer_indices(num_hidden_layers, multilayer_fusion)
        self.num_fusion_layers = len(self.selected_layers)

        self.spatial_branch = SpatialPyramidBranch(
            in_dim=self.vision_dim, embed_dim=embed_dim, width=branch_width,
            token_dropout=token_dropout, head_dropout=branch_dropout,
            num_layers=self.num_fusion_layers,
        ).to(self.device)
        self.alpha = nn.Parameter(torch.tensor(0.0, dtype=torch.float32, device=self.device))
        self.log_scale = nn.Parameter(torch.tensor(math.log(ZERO_SHOT_SCALE), dtype=torch.float32, device=self.device))
        if learn_prototypes:
            self.proto_delta = nn.Parameter(
                torch.zeros(self.num_classes, embed_dim, dtype=torch.float32, device=self.device)
            )
        else:
            self.register_parameter("proto_delta", None)

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _encode_prototypes(self, full_model, processor, class_names: List[str]) -> torch.Tensor:
        templates = PROMPT_TEMPLATES[self.dataset]
        prototypes = []
        for name in class_names:
            texts = [t.format(name).lower() for t in templates]
            inputs = processor(text=texts, padding="max_length", max_length=64,
                               truncation=True, return_tensors="pt")
            text_inputs = {k: v.to(self.device) for k, v in inputs.items()
                           if k in ("input_ids", "attention_mask")}
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.use_cuda):
                feats = _pooled(full_model.get_text_features(**text_inputs))
            feats = F.normalize(feats.float(), dim=-1)                 # per-template L2
            prototypes.append(F.normalize(feats.mean(dim=0), dim=-1))  # class mean, L2
        return torch.stack(prototypes, dim=0).cpu()

    # ------------------------------------------------------------------ #
    def train(self, mode: bool = True):
        super().train(mode)
        self.vision_model.eval()  # frozen tower is always in eval mode
        return self

    def encode_vision(self, pixel_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run frozen Branch A once and return ``(v_base (B, D) FP32, patch_grid)``."""
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.use_cuda):
            pv = pixel_values.to(self.frozen_dtype)
            if self.num_fusion_layers > 1:
                out = self.vision_model(pixel_values=pv, output_hidden_states=True)
            else:
                out = self.vision_model(pixel_values=pv)
            pooled, patch_grid = _extract_vision_outputs(out, self.selected_layers)
            del out
        return F.normalize(pooled.float(), dim=-1), patch_grid.detach().to(self.frozen_dtype)

    def encode_base(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.encode_vision(pixel_values)[0]

    def encode_spatial(self, patch_grid: torch.Tensor) -> torch.Tensor:
        if not self.use_cuda:
            patch_grid = patch_grid.float()
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.use_cuda):
            v_spatial = self.spatial_branch(patch_grid)
        return F.normalize(v_spatial.float(), dim=-1)

    def logit_scale(self) -> torch.Tensor:
        return self.log_scale.clamp(math.log(5.0), math.log(60.0)).exp()

    def layer_weights(self) -> Optional[List[float]]:
        if self.spatial_branch.layer_fusion is None:
            return None
        return [float(w) for w in self.spatial_branch.layer_fusion.layer_weights().detach().cpu()]

    def effective_prototypes(self, zero_shot: bool = False) -> torch.Tensor:
        if zero_shot or self.proto_delta is None:
            return self.text_prototypes
        return F.normalize(self.text_prototypes + self.proto_delta, dim=-1)

    def forward_from_vision(self, v_base: torch.Tensor, patch_grid: Optional[torch.Tensor] = None,
                            force_zero_alpha: bool = False) -> torch.Tensor:
        v_base = F.normalize(v_base.float(), dim=-1)
        if force_zero_alpha:
            return ZERO_SHOT_SCALE * (v_base @ self.effective_prototypes(zero_shot=True).T)
        if patch_grid is None:
            raise ValueError("patch_grid is required when force_zero_alpha=False")
        v_spatial = self.encode_spatial(patch_grid)
        v_final = F.normalize(v_base + self.alpha * v_spatial, dim=-1)
        return self.logit_scale() * (v_final @ self.effective_prototypes(zero_shot=False).T)

    def forward(self, pixel_values: Optional[torch.Tensor], force_zero_alpha: bool = False,
                v_base: Optional[torch.Tensor] = None,
                patch_grid: Optional[torch.Tensor] = None) -> torch.Tensor:
        if force_zero_alpha:
            if v_base is None:
                v_base = self.encode_base(pixel_values)
            return self.forward_from_vision(v_base, None, force_zero_alpha=True)
        if v_base is None or patch_grid is None:
            vb, pg = self.encode_vision(pixel_values)
            if v_base is None:
                v_base = vb
            if patch_grid is None:
                patch_grid = pg
        return self.forward_from_vision(v_base, patch_grid, force_zero_alpha=False)

    # ------------------------------------------------------------------ #
    def branch_parameters(self) -> List[nn.Parameter]:
        """Spatial branch weights excluding the scalar layer-fusion logits."""
        return [p for n, p in self.spatial_branch.named_parameters() if n != "layer_fusion.logits"]

    def gate_parameters(self) -> List[nn.Parameter]:
        """Scalar gating parameters trained with lr_alpha and zero weight decay."""
        params = [self.alpha, self.log_scale]
        if self.spatial_branch.layer_fusion is not None:
            params.append(self.spatial_branch.layer_fusion.logits)
        return params

    def trainable_parameters(self) -> List[nn.Parameter]:
        params = self.branch_parameters() + self.gate_parameters()
        if self.proto_delta is not None:
            params.append(self.proto_delta)
        return params

    def get_trainable_state_dict(self) -> Dict[str, object]:
        """Lightweight state (CPU tensors) — never includes frozen SigLIP 2 weights."""
        state: Dict[str, object] = {
            "spatial_branch": {k: v.detach().cpu() for k, v in self.spatial_branch.state_dict().items()},
            "alpha": self.alpha.detach().cpu(),
            "log_scale": self.log_scale.detach().cpu(),
        }
        if self.proto_delta is not None:
            state["proto_delta"] = self.proto_delta.detach().cpu()
        return state

    def load_trainable_state_dict(self, state: Dict[str, object]) -> None:
        self.spatial_branch.load_state_dict(state["spatial_branch"])
        with torch.no_grad():
            self.alpha.copy_(torch.as_tensor(state["alpha"], dtype=torch.float32))
            self.log_scale.copy_(torch.as_tensor(state["log_scale"], dtype=torch.float32))
            if "proto_delta" in state:
                if self.proto_delta is None:
                    raise ValueError("Checkpoint contains 'proto_delta', but model was created with learn_prototypes=False")
                self.proto_delta.copy_(torch.as_tensor(state["proto_delta"], dtype=torch.float32))
            elif self.proto_delta is not None:
                raise ValueError("Model has learn_prototypes=True, but checkpoint is missing 'proto_delta'")
