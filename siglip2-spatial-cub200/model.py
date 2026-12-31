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

from config import VALID_FUSION_MODES
from data_cub import is_clip_backbone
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


def _inv_softplus(y: float) -> float:
    """Inverse of softplus(x) = log(1 + exp(x)) for positive y."""
    if y <= 0.0:
        raise ValueError(f"softplus inverse requires y > 0, got {y}")
    return y + math.log(-math.expm1(-y)) if y > 20.0 else math.log(math.expm1(y))


class DynamicFusionGate(nn.Module):
    """Per-image positive fusion weight ``alpha(x) = softplus(bias_0 + MLP([v_base, v_spatial]))``.

    The final projection is zero-initialized and ``bias_0 = inv_softplus(alpha_init)``, so at step 0
    every image receives ``alpha(x) == alpha_init`` identically to scalar/channel gating while keeping
    first-step gradients wrt both Branch B and the gate's output layer strictly non-zero.
    """

    def __init__(self, embed_dim: int, alpha_init: float = 0.05, hidden_dim: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim * 2, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.base_logit = nn.Parameter(torch.tensor(_inv_softplus(alpha_init), dtype=torch.float32))

    def baseline_alpha(self) -> float:
        return float(F.softplus(self.base_logit.detach()).item())

    def forward(self, v_base: torch.Tensor, v_spatial: torch.Tensor) -> torch.Tensor:
        x = torch.cat((v_base, v_spatial), dim=-1)
        delta = self.fc2(self.act(self.norm(self.fc1(x))))
        return F.softplus(delta + self.base_logit)  # (B, 1), strictly positive


def _select_layer_indices(num_hidden_layers: int, multilayer: bool, num_layers: int = 3) -> Tuple[int, ...]:
    """Return strictly increasing 1-indexed Transformer layer numbers to tap.

    - ``multilayer=False`` -> ``(L,)``
    - ``num_layers=3`` -> ``(2L/3, 5L/6, L)``, e.g. ``(18, 23, 27)`` on 27-layer So400m
    - ``num_layers=5`` -> 5 evenly spaced upper-half layers in ``[L/2, L]``,
      e.g. ``(14, 17, 20, 24, 27)`` on 27-layer So400m
    """
    if not multilayer or num_layers <= 1 or num_hidden_layers < 2:
        return (num_hidden_layers,)
    if num_layers == 3 and num_hidden_layers >= 3:
        l3 = num_hidden_layers
        l2 = max(1, min(l3 - 1, (5 * num_hidden_layers + 3) // 6))
        l1 = max(1, min(l2 - 1, (2 * num_hidden_layers + 1) // 3))
        return (l1, l2, l3)
    k = min(num_layers, num_hidden_layers)
    raw = [max(1, int(round(num_hidden_layers * (0.5 + 0.5 * i / (k - 1))))) for i in range(k)]
    raw[-1] = num_hidden_layers
    for i in range(k - 2, -1, -1):
        raw[i] = max(1, min(raw[i], raw[i + 1] - 1))
    for i in range(1, k):
        if raw[i] <= raw[i - 1]:
            raw[i] = raw[i - 1] + 1
    return tuple(raw)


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
    def __init__(self, model_id: str, class_names: List[str], embed_dim: int = 0,
                 device: str = "cuda", precomputed_prototypes: Optional[torch.Tensor] = None,
                 branch_width: int = 256, token_dropout: float = 0.15,
                 spatial_token_drop: bool = False,
                 branch_dropout: float = 0.4, multilayer_fusion: bool = True,
                 num_fusion_layers: int = 3,
                 use_coordconv: bool = True, use_cbam: bool = True,
                 pyramid_scales: int = 2, fusion_mode: str = "scalar",
                 alpha_init: float = 0.05, learn_prototypes: bool = False,
                 dataset: str = "cub200"):
        super().__init__()
        if dataset not in PROMPT_TEMPLATES:
            raise ValueError(f"Unknown dataset {dataset!r}; expected one of {tuple(PROMPT_TEMPLATES)}")
        if fusion_mode not in VALID_FUSION_MODES:
            raise ValueError(f"Unknown fusion_mode {fusion_mode!r}; expected one of {VALID_FUSION_MODES}")
        if alpha_init <= 0.0:
            raise ValueError(f"alpha_init must be > 0, got {alpha_init!r}")

        self.device = torch.device(device)
        self.use_cuda = self.device.type == "cuda"
        # FP16 on GPU (as designed); FP32 fallback on CPU where FP16 kernels are unsupported/slow.
        self.frozen_dtype = torch.float16 if self.use_cuda else torch.float32
        self.model_id = model_id
        self.is_clip = is_clip_backbone(model_id)
        self.num_classes = len(class_names)
        self.dataset = dataset
        self.branch_width = branch_width
        self.token_dropout = token_dropout
        self.spatial_token_drop = spatial_token_drop
        self.branch_dropout = branch_dropout
        self.multilayer_fusion = multilayer_fusion
        self.use_coordconv = use_coordconv
        self.use_cbam = use_cbam
        self.pyramid_scales = pyramid_scales
        self.fusion_mode = fusion_mode
        self.alpha_init = float(alpha_init)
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

        detected_embed_dim = int(prototypes.shape[1])
        if embed_dim > 0 and embed_dim != detected_embed_dim:
            print(f"[backbone] overriding requested embed_dim={embed_dim} -> detected {detected_embed_dim} for {model_id}")
        self.embed_dim = detected_embed_dim
        if prototypes.shape != (self.num_classes, self.embed_dim):
            raise ValueError(f"text_prototypes has shape {tuple(prototypes.shape)}, "
                             f"expected {(self.num_classes, self.embed_dim)}")
        self.register_buffer("text_prototypes", prototypes.to(self.device, torch.float32))

        # Keep only the frozen vision tower (+ CLIP's visual_projection when present); drop text tower.
        self.vision_model = full_model.vision_model.to(self.device, self.frozen_dtype)
        for p in self.vision_model.parameters():
            p.requires_grad_(False)
        self.vision_model.eval()
        vis_proj = getattr(full_model, "visual_projection", None)
        if vis_proj is not None:
            self.visual_projection = vis_proj.to(self.device, self.frozen_dtype)
            for p in self.visual_projection.parameters():
                p.requires_grad_(False)
            self.visual_projection.eval()
        else:
            self.visual_projection = None
        del full_model
        gc.collect()
        if self.use_cuda:
            torch.cuda.empty_cache()

        # Auto-detect vision hidden dimension and relative ViT tap layers (Base/Large/So400m/Giant).
        v_cfg = getattr(self.vision_model, "config", None)
        self.vision_dim = int(getattr(v_cfg, "hidden_size", self.embed_dim))
        num_hidden_layers = int(getattr(v_cfg, "num_hidden_layers", 27))
        self.selected_layers = _select_layer_indices(num_hidden_layers, multilayer_fusion, num_fusion_layers)
        self.num_fusion_layers = len(self.selected_layers)
        print(f"[backbone] {model_id} | vision_dim={self.vision_dim} -> embed_dim={self.embed_dim} "
              f"| layers={self.selected_layers}/{num_hidden_layers}")

        self.spatial_branch = SpatialPyramidBranch(
            in_dim=self.vision_dim, embed_dim=self.embed_dim, width=branch_width,
            token_dropout=token_dropout, head_dropout=branch_dropout,
            num_layers=self.num_fusion_layers, use_coordconv=use_coordconv,
            use_cbam=use_cbam, pyramid_scales=pyramid_scales,
            spatial_token_drop=spatial_token_drop,
        ).to(self.device)

        if fusion_mode == "scalar":
            self.alpha = nn.Parameter(torch.tensor(self.alpha_init, dtype=torch.float32, device=self.device))
            self.dynamic_gate = None
        elif fusion_mode == "channel":
            self.alpha = nn.Parameter(
                torch.full((self.embed_dim,), self.alpha_init, dtype=torch.float32, device=self.device)
            )
            self.dynamic_gate = None
        else:  # "dynamic"
            self.register_parameter("alpha", None)
            self.dynamic_gate = DynamicFusionGate(self.embed_dim, alpha_init=self.alpha_init).to(self.device)
        self._last_dynamic_mean: float = self.alpha_init

        self.log_scale = nn.Parameter(torch.tensor(math.log(ZERO_SHOT_SCALE), dtype=torch.float32, device=self.device))
        if learn_prototypes:
            self.proto_delta = nn.Parameter(
                torch.zeros(self.num_classes, self.embed_dim, dtype=torch.float32, device=self.device)
            )
        else:
            self.register_parameter("proto_delta", None)

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _encode_prototypes(self, full_model, processor, class_names: List[str]) -> torch.Tensor:
        templates = PROMPT_TEMPLATES[self.dataset]
        max_len = 77 if self.is_clip else 64
        prototypes = []
        for name in class_names:
            texts = [t.format(name).lower() for t in templates]
            inputs = processor(text=texts, padding="max_length", max_length=max_len,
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
        if self.visual_projection is not None:
            self.visual_projection.eval()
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
            if self.visual_projection is not None:
                pooled = self.visual_projection(pooled)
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

    def alpha_summary(self) -> float:
        """Representative scalar fusion strength for progress logs and metrics.csv."""
        if self.fusion_mode == "scalar":
            return float(self.alpha.detach().item())
        if self.fusion_mode == "channel":
            return float(self.alpha.detach().mean().item())
        return float(self._last_dynamic_mean)

    def alpha_detail_str(self) -> str:
        """Detailed human-readable fusion gate summary for eval_summary.txt."""
        if self.fusion_mode == "scalar":
            return f"scalar alpha = {self.alpha.detach().item():.4f}"
        if self.fusion_mode == "channel":
            a = self.alpha.detach().float()
            return (f"channel vector ({a.numel()}d) mean={a.mean().item():.4f} "
                    f"std={a.std().item():.4f} [{a.min().item():.4f}, {a.max().item():.4f}]")
        return (f"dynamic MLP gate (batch mean={self._last_dynamic_mean:.4f}, "
                f"base softplus={self.dynamic_gate.baseline_alpha():.4f})")

    def layer_weights(self) -> Optional[List[float]]:
        if self.spatial_branch.layer_fusion is None:
            return None
        return [float(w) for w in self.spatial_branch.layer_fusion.layer_weights().detach().cpu()]

    def effective_prototypes(self, zero_shot: bool = False) -> torch.Tensor:
        if zero_shot or self.proto_delta is None:
            return self.text_prototypes
        return F.normalize(self.text_prototypes + self.proto_delta, dim=-1)

    def _fuse_vectors(self, v_base: torch.Tensor, v_spatial: torch.Tensor) -> torch.Tensor:
        if self.fusion_mode == "scalar":
            return F.normalize(v_base + self.alpha * v_spatial, dim=-1)
        if self.fusion_mode == "channel":
            return F.normalize(v_base + self.alpha.unsqueeze(0) * v_spatial, dim=-1)
        gate = self.dynamic_gate(v_base, v_spatial)  # (B, 1)
        self._last_dynamic_mean = float(gate.detach().mean().item())
        return F.normalize(v_base + gate * v_spatial, dim=-1)

    def forward_from_vision(self, v_base: torch.Tensor, patch_grid: Optional[torch.Tensor] = None,
                            force_zero_alpha: bool = False) -> torch.Tensor:
        v_base = F.normalize(v_base.float(), dim=-1)
        if force_zero_alpha:
            return ZERO_SHOT_SCALE * (v_base @ self.effective_prototypes(zero_shot=True).T)
        if patch_grid is None:
            raise ValueError("patch_grid is required when force_zero_alpha=False")
        v_spatial = self.encode_spatial(patch_grid)
        v_final = self._fuse_vectors(v_base, v_spatial)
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

    def build_inference_head(self, state: Dict[str, object]):
        """Build a lightweight eval callable ``fn(v_base, patch_grid) -> logits`` from a saved state dict."""
        branch = SpatialPyramidBranch(
            in_dim=self.vision_dim, embed_dim=self.embed_dim, width=self.branch_width,
            token_dropout=self.token_dropout, head_dropout=self.branch_dropout,
            num_layers=self.num_fusion_layers, use_coordconv=self.use_coordconv,
            use_cbam=self.use_cbam, pyramid_scales=self.pyramid_scales,
            spatial_token_drop=self.spatial_token_drop,
        ).to(self.device)
        branch.load_state_dict(state["spatial_branch"])
        branch.eval()

        dyn_gate = None
        alpha_t = None
        if self.fusion_mode == "dynamic":
            dyn_gate = DynamicFusionGate(self.embed_dim, alpha_init=self.alpha_init).to(self.device)
            dyn_gate.load_state_dict(state["dynamic_gate"])
            dyn_gate.eval()
        else:
            alpha_t = torch.as_tensor(state["alpha"], dtype=torch.float32, device=self.device)

        scale_t = torch.as_tensor(state["log_scale"], dtype=torch.float32, device=self.device).clamp(
            math.log(5.0), math.log(60.0)
        ).exp()
        if "proto_delta" in state:
            delta = torch.as_tensor(state["proto_delta"], dtype=torch.float32, device=self.device)
            protos = F.normalize(self.text_prototypes + delta, dim=-1)
        else:
            protos = self.text_prototypes

        use_cuda = self.use_cuda
        fusion_mode = self.fusion_mode

        @torch.no_grad()
        def _run(v_base: torch.Tensor, patch_grid: torch.Tensor) -> torch.Tensor:
            vb = F.normalize(v_base.float(), dim=-1)
            pg = patch_grid if use_cuda else patch_grid.float()
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                v_sp = branch(pg)
            v_sp = F.normalize(v_sp.float(), dim=-1)
            if fusion_mode == "scalar":
                vf = F.normalize(vb + alpha_t * v_sp, dim=-1)
            elif fusion_mode == "channel":
                vf = F.normalize(vb + alpha_t.unsqueeze(0) * v_sp, dim=-1)
            else:
                vf = F.normalize(vb + dyn_gate(vb, v_sp) * v_sp, dim=-1)
            return scale_t * (vf @ protos.T)

        return _run

    # ------------------------------------------------------------------ #
    def branch_parameters(self) -> List[nn.Parameter]:
        """Spatial branch + dynamic-gate MLP weights (trained with lr_branch and weight_decay)."""
        params = [p for n, p in self.spatial_branch.named_parameters() if n != "layer_fusion.logits"]
        if self.dynamic_gate is not None:
            params.extend(p for n, p in self.dynamic_gate.named_parameters() if n != "base_logit")
        return params

    def gate_parameters(self) -> List[nn.Parameter]:
        """Gating & temperature parameters trained with lr_alpha and zero weight decay."""
        params = [self.log_scale]
        if self.alpha is not None:
            params.insert(0, self.alpha)
        if self.dynamic_gate is not None:
            params.insert(0, self.dynamic_gate.base_logit)
        if self.spatial_branch.layer_fusion is not None:
            params.append(self.spatial_branch.layer_fusion.logits)
        return params

    def frozen_parameters(self) -> List[nn.Parameter]:
        params = list(self.vision_model.parameters())
        if self.visual_projection is not None:
            params.extend(self.visual_projection.parameters())
        return params

    def trainable_parameters(self) -> List[nn.Parameter]:
        params = self.branch_parameters() + self.gate_parameters()
        if self.proto_delta is not None:
            params.append(self.proto_delta)
        return params

    def get_trainable_state_dict(self) -> Dict[str, object]:
        """Lightweight state (CPU tensors) — never includes frozen SigLIP 2 weights."""
        state: Dict[str, object] = {
            "fusion_mode": self.fusion_mode,
            "spatial_branch": {k: v.detach().cpu() for k, v in self.spatial_branch.state_dict().items()},
            "log_scale": self.log_scale.detach().cpu(),
        }
        if self.alpha is not None:
            state["alpha"] = self.alpha.detach().cpu()
        if self.dynamic_gate is not None:
            state["dynamic_gate"] = {k: v.detach().cpu() for k, v in self.dynamic_gate.state_dict().items()}
        if self.proto_delta is not None:
            state["proto_delta"] = self.proto_delta.detach().cpu()
        return state

    def load_trainable_state_dict(self, state: Dict[str, object]) -> None:
        saved_mode = state.get("fusion_mode", "scalar")
        if saved_mode != self.fusion_mode:
            raise ValueError(f"Checkpoint fusion_mode={saved_mode!r} does not match model fusion_mode={self.fusion_mode!r}")
        self.spatial_branch.load_state_dict(state["spatial_branch"])
        with torch.no_grad():
            if self.alpha is not None:
                self.alpha.copy_(torch.as_tensor(state["alpha"], dtype=torch.float32, device=self.device))
            if self.dynamic_gate is not None:
                self.dynamic_gate.load_state_dict(state["dynamic_gate"])
            self.log_scale.copy_(torch.as_tensor(state["log_scale"], dtype=torch.float32, device=self.device))
            if "proto_delta" in state:
                if self.proto_delta is None:
                    raise ValueError("Checkpoint contains 'proto_delta', but model was created with learn_prototypes=False")
                self.proto_delta.copy_(torch.as_tensor(state["proto_delta"], dtype=torch.float32, device=self.device))
            elif self.proto_delta is not None:
                raise ValueError("Model has learn_prototypes=True, but checkpoint is missing 'proto_delta'")
