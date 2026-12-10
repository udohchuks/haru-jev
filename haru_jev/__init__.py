"""haru_jev: Full-Duplex Haru-4B + 8-Layer EAGLE-3 Bridge + LiquidAI/d1-Omni-2B."""

from .bridge import Eagle3LayerTap, find_all_full_attention_layers, find_full_attention_layers

__all__ = [
    "Eagle3LayerTap",
    "find_all_full_attention_layers",
    "find_full_attention_layers",
]
