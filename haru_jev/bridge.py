"""EAGLE-3 Multi-Layer Feature Fusion Bridge (`arXiv:2503.01840`) from frozen Haru-4B to Jeva.

Hooks Haru-4B's verified Full-Attention layers (`[7, 19, 31]`), applies deterministic
per-channel standardization (zeroing dead/quantization-dominated outlier channels),
concatenates `[B, K, 7680]`, and projects to `Qwen3-0.6B` embedding scale `[B, K, 1024]`.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Sequence

import torch
from torch import nn


def find_all_full_attention_layers(
    haru_lm: nn.Module,
    default: tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31),
) -> tuple[int, ...]:
    """Return ALL Full-Attention layer indices on `haru_lm` (8 layers on Haru-4B / Qwen3.5-4B)."""
    layers = getattr(haru_lm, "layers", None)
    if layers is None or len(layers) == 0:
        return default
    full_attn_indices = []
    for idx, layer in enumerate(layers):
        layer_type = getattr(layer, "layer_type", None)
        has_full = layer_type == "full_attention" or (
            hasattr(layer, "self_attn") and not hasattr(layer, "linear_attn")
        )
        if has_full:
            full_attn_indices.append(idx)
    if full_attn_indices:
        return tuple(full_attn_indices)
    n = len(layers)
    return tuple(i for i in default if i < n) or (n - 1,)


def find_full_attention_layers(
    haru_lm: nn.Module,
    default: tuple[int, int, int] = (7, 19, 31),
) -> tuple[int, int, int]:
    """Inspect `haru_lm.layers` to verify early/mid/late Full-Attention layer indices."""
    layers = getattr(haru_lm, "layers", None)
    if layers is None or len(layers) == 0:
        return default
    full_attn_indices = []
    for idx, layer in enumerate(layers):
        layer_type = getattr(layer, "layer_type", None)
        has_full = layer_type == "full_attention" or (
            hasattr(layer, "self_attn") and not hasattr(layer, "linear_attn")
        )
        if has_full:
            full_attn_indices.append(idx)
    if len(full_attn_indices) >= 3:
        early = full_attn_indices[min(1, len(full_attn_indices) - 3)]
        mid = full_attn_indices[len(full_attn_indices) // 2]
        late = full_attn_indices[-1]
        return (early, mid, late)
    n = len(layers)
    return (min(default[0], n - 1), min(default[1], n - 1), min(default[2], n - 1))


class Eagle3LayerTap(nn.Module):
    """Per-channel standardized Concat + 2-Layer MLP bridge (~8.9M params at H=2560, D=1024)."""

    def __init__(
        self,
        haru_hidden_size: int = 2560,
        jeva_hidden_size: int = 1024,
        mid_dim: int = 1024,
        layer_indices: Sequence[int] = (7, 19, 31),
        max_window: int = 450,
    ):
        super().__init__()
        self.haru_hidden_size = int(haru_hidden_size)
        self.jeva_hidden_size = int(jeva_hidden_size)
        self.layer_indices = tuple(int(i) for i in layer_indices)
        self.max_window = int(max_window)

        for i in range(len(self.layer_indices)):
            self.register_buffer(f"chan_mean_{i}", torch.zeros(self.haru_hidden_size))
            self.register_buffer(f"chan_inv_std_{i}", torch.ones(self.haru_hidden_size))

        self.proj = nn.Sequential(
            nn.Linear(self.haru_hidden_size * len(self.layer_indices), mid_dim),
            nn.SiLU(),
            nn.Linear(mid_dim, self.jeva_hidden_size),
            nn.LayerNorm(self.jeva_hidden_size, elementwise_affine=False),
        )
        # Match Qwen3-0.6B token embedding std (~0.03-0.05) at initialization
        self.out_scale = nn.Parameter(torch.tensor(0.05))

        self._hooks: list[Any] = []
        self._frame_ring: dict[int, deque[torch.Tensor]] = {
            idx: deque(maxlen=self.max_window) for idx in self.layer_indices
        }

    def attach_hooks(self, haru_lm: nn.Module) -> None:
        """Attach non-intrusive forward hooks to frozen Haru-4B layers."""
        self.remove_hooks()
        layers = getattr(haru_lm, "layers", None)
        if layers is None:
            raise AttributeError("Expected `haru_lm.layers` ModuleList on Haru backbone.")
        for idx in self.layer_indices:
            buf = self._frame_ring[idx]

            def _make_hook(target_buf: deque[torch.Tensor]):
                def _hook(_mod, _inp, output):
                    h = output[0] if isinstance(output, tuple) else output
                    frame = h[:, -1, :].detach() if h.ndim == 3 else h.detach()
                    target_buf.append(frame)

                return _hook

            self._hooks.append(layers[idx].register_forward_hook(_make_hook(buf)))

    def remove_hooks(self) -> None:
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()

    def clear_buffer(self) -> None:
        for buf in self._frame_ring.values():
            buf.clear()

    def buffered_frames(self) -> int:
        return min(len(buf) for buf in self._frame_ring.values())

    def get_window(self, max_frames: int | None = None) -> tuple[torch.Tensor, ...]:
        """Return tuple of `[1, K, H]` tensors from the rolling ring buffer."""
        k = self.buffered_frames()
        if max_frames is not None:
            k = min(k, max_frames)
        if k == 0:
            raise RuntimeError("Eagle3LayerTap buffer is empty.")
        return tuple(torch.stack(list(self._frame_ring[idx])[-k:], dim=1) for idx in self.layer_indices)

    @torch.no_grad()
    def fit_channel_stats(self, loader: Any) -> None:
        """Two-pass deterministic per-channel mean & safe inverse-std over the full train loader.

        Zeros out dead or quantization-dominated constant channels (`std <= max(1e-2, 1e-3 * |mean|)`)
        so 1-ULP bf16/fp16 shifts on 10,000x outlier channels never produce ±10 square-wave noise.
        """
        n_layers = len(self.layer_indices)
        sums = [torch.zeros(self.haru_hidden_size, dtype=torch.float64) for _ in range(n_layers)]
        count = 0
        for batch in loader:
            mask = batch["audio_mask"].bool()
            for l_i in range(n_layers):
                vals = batch["layer_states"][l_i][mask].to(torch.float64)
                sums[l_i] += vals.sum(dim=0)
            count += int(mask.sum().item())
        if count == 0:
            return
        means_f64 = [s / count for s in sums]

        sq_diffs = [torch.zeros(self.haru_hidden_size, dtype=torch.float64) for _ in range(n_layers)]
        for batch in loader:
            mask = batch["audio_mask"].bool()
            for l_i in range(n_layers):
                vals = batch["layer_states"][l_i][mask].to(torch.float64) - means_f64[l_i]
                sq_diffs[l_i] += (vals * vals).sum(dim=0)

        dev = self.proj[0].weight.device
        for l_i in range(n_layers):
            mean = means_f64[l_i].to(dtype=torch.float32, device=dev)
            std = (sq_diffs[l_i] / count).clamp_min(0.0).sqrt().to(dtype=torch.float32, device=dev)
            min_active_std = torch.maximum(torch.full_like(std, 1e-2), 1e-3 * mean.abs())
            inv_std = torch.where(std > min_active_std, 1.0 / std.clamp_min(1e-6), torch.zeros_like(std))
            getattr(self, f"chan_mean_{l_i}").copy_(mean)
            getattr(self, f"chan_inv_std_{l_i}").copy_(inv_std)

    def forward(self, layer_states: Sequence[torch.Tensor]) -> torch.Tensor:
        """Standardize per-channel + Concat + MLP -> `[B, K, D]`."""
        if len(layer_states) != len(self.layer_indices):
            raise ValueError(f"Expected {len(self.layer_indices)} layer tensors, got {len(layer_states)}")
        target_dtype = self.proj[0].weight.dtype
        standardized = []
        for i, h in enumerate(layer_states):
            mean = getattr(self, f"chan_mean_{i}")
            inv_std = getattr(self, f"chan_inv_std_{i}")
            z = ((h.float() - mean) * inv_std).clamp(-10.0, 10.0)
            standardized.append(z.to(target_dtype))
        x_cat = torch.cat(standardized, dim=-1)
        return self.proj(x_cat) * self.out_scale.to(target_dtype)
