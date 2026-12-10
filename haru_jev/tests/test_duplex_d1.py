"""Fast CPU unit tests for Haru-D1 duplex sequence assembly, system-inject masking, and 8-layer bridge."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from haru_jev.bridge import Eagle3LayerTap, find_all_full_attention_layers
from haru_jev.build_duplex_d1_data import EOP_ID, PAD_ID
from haru_jev.train_haru_d1_duplex import assemble_call_sequence, compute_haru_duplex_losses


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [10 + (ord(c) % 50) for c in text[:24]] or [10]


def test_assemble_call_sequence_with_mid_call_system_inject():
    tok = _FakeTokenizer()
    t_total = 30
    rec = {
        "system_prompt": "Helpful voice assistant.",
        "segments": [
            {"type": "duplex", "start_f": 0, "end_f": 16},
            {"type": "system_inject", "text": "Tool result (calendar_set): Added for 10 AM."},
            {"type": "duplex", "start_f": 16, "end_f": t_total},
        ],
        "user_latents": torch.randn(t_total, 64, dtype=torch.float16),
        "model_latents": torch.randn(t_total, 64, dtype=torch.float16),
        "model_tokens": torch.full((t_total,), PAD_ID, dtype=torch.int32),
        "ref_latents": torch.randn(8, 64, dtype=torch.float16),
        "d1_audio_targets": torch.randn(t_total, 32, dtype=torch.bfloat16),
        "user_audio_frames": 10,
    }
    seq = assemble_call_sequence(rec, tok, max_seq_len=512)
    # Card + 8 ref + 16 duplex + 24 system_inject + 14 duplex = 86 tokens
    n_card = len(tok.encode("<|im_start|>system\nHelpful voice assistant.<|im_end|>\n"))
    n_inj = len(tok.encode("<|im_start|>system\nTool result (calendar_set): Added for 10 AM.\n<|im_end|>\n"))
    assert seq["tokens"].shape[0] == n_card + 8 + 16 + n_inj + 14

    # Card has masks=0, loss=0
    assert seq["model_mask"][:n_card].sum() == 0
    assert seq["user_mask"][:n_card].sum() == 0
    assert seq["loss_mask"][:n_card].sum() == 0

    # Ref has model_mask=1, user_mask=0, loss=0, last token = EOP
    ref_slice = slice(n_card, n_card + 8)
    assert seq["model_mask"][ref_slice].sum() == 8
    assert seq["user_mask"][ref_slice].sum() == 0
    assert seq["loss_mask"][ref_slice].sum() == 0
    assert int(seq["tokens"][n_card + 7]) == EOP_ID

    # Mid-call system_inject has masks=0, loss=0, align=0
    inj_start = n_card + 8 + 16
    inj_slice = slice(inj_start, inj_start + n_inj)
    assert seq["model_mask"][inj_slice].sum() == 0
    assert seq["user_mask"][inj_slice].sum() == 0
    assert seq["loss_mask"][inj_slice].sum() == 0
    assert seq["align_mask"][inj_slice].sum() == 0

    # Post-injection duplex has masks=1,1 and loss=1
    post_slice = slice(inj_start + n_inj, inj_start + n_inj + 14)
    assert seq["model_mask"][post_slice].sum() == 14
    assert seq["user_mask"][post_slice].sum() == 14
    assert seq["loss_mask"][post_slice].sum() == 14

    # Only first 10 user_audio_frames have align_mask=1
    assert int(seq["align_mask"].sum()) == 10


def test_listening_only_african_en_never_sets_model_loss_mask():
    tok = _FakeTokenizer()
    t_total = 20
    rec = {
        "system_prompt": "African English listening.",
        "segments": [{"type": "duplex", "start_f": 0, "end_f": t_total}],
        "user_latents": torch.randn(t_total, 64, dtype=torch.float16),
        "model_latents": None,
        "model_tokens": None,
        "ref_latents": None,
        "d1_audio_targets": torch.randn(t_total, 32, dtype=torch.bfloat16),
    }
    seq = assemble_call_sequence(rec, tok)
    assert seq["model_mask"].sum() == 0
    assert seq["loss_mask"].sum() == 0
    assert int(seq["user_mask"].sum()) == t_total
    assert int(seq["align_mask"].sum()) == t_total


def test_8_layer_bridge_and_jvp_free_fm_gradients():
    layers = [
        SimpleNamespace(layer_type="full_attention" if (i + 1) % 4 == 0 else "linear_attention")
        for i in range(32)
    ]
    indices = find_all_full_attention_layers(SimpleNamespace(layers=layers))
    assert indices == (3, 7, 11, 15, 19, 23, 27, 31)

    bridge = Eagle3LayerTap(haru_hidden_size=16, jeva_hidden_size=32, mid_dim=32, layer_indices=indices)
    tapped = [torch.randn(1, 10, 16, requires_grad=True) for _ in indices]
    out = bridge(tapped)
    tgt = torch.randn(1, 10, 32)
    loss = torch.nn.functional.smooth_l1_loss(out, tgt)
    loss.backward()
    assert bridge.proj[0].weight.grad is not None
    assert tapped[0].grad is not None
