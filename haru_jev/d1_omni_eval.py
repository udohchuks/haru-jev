"""Native `LiquidAI/d1-Omni-2B` audio feature extraction and bridge-vs-stock evaluation.

- `extract_d1_audio_targets`: runs frozen `d1-Omni-2B.model.get_audio_features()` on 16 kHz audio
  and interpolates `[T_d1, 2048]` (12.5 Hz) to `[T_haru, 2048]` (7.5 Hz) for `SmoothL1` alignment.
- `score_d1_from_audio_embeds`: injects continuous `[T, 2048]` embeddings directly into
  `<|vision_start|><|audio|>...<|vision_end|>` (`audio_token_id = 125031`) using `d1-Omni-2B`'s
  native `state_attention` context manager and `prompt.readout`.
- `evaluate_bridge_vs_stock_d1`: compares `Haru-4B + Eagle3LayerTap -> d1-Omni-2B` side-by-side
  against `d1-Omni-2B`'s own stock audio encoder on held-out unseen speakers (`SLURP`, `Expresso`,
  `nigerian_accented_english`).
"""

from __future__ import annotations

import importlib
import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

D1_OMNI_REPO = "LiquidAI/d1-Omni-2B"


def load_d1_modules(d1_model: Any) -> tuple[Any, Any]:
    """Return `(prompt_mod, attention_mod)` from the loaded `d1-Omni-2B` HF dynamic package."""
    pkg = d1_model.__class__.__module__.rsplit(".", 1)[0]
    return importlib.import_module(f"{pkg}.prompt"), importlib.import_module(f"{pkg}.attention")


@torch.no_grad()
def extract_d1_audio_targets(
    d1_model: Any,
    processor: Any,
    wav_16k: np.ndarray,
    target_frames: int,
    device: torch.device,
) -> torch.Tensor:
    """Extract frozen `d1-Omni-2B` continuous audio embeddings and resample to `target_frames` (7.5 Hz).

    Returns `[target_frames, 2048]` in `bfloat16` on CPU.
    """
    wav = np.asarray(wav_16k, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if len(wav) < 400:
        wav = np.pad(wav, (0, 400 - len(wav)))

    feats = processor.feature_extractor(wav, sampling_rate=16000, return_tensors="pt")
    in_feats = feats["input_features"].to(device)
    feat_mask = feats.get("feature_attention_mask")
    if feat_mask is None:
        feat_mask = torch.ones((in_feats.shape[0], in_feats.shape[-1]), dtype=torch.long)
    feat_mask = feat_mask.to(device)

    audio_embeds = d1_model.model.get_audio_features(in_feats, feat_mask)  # [T_d1, 2048]
    if audio_embeds.shape[0] != target_frames:
        # Linear interpolation along time dimension: [1, 2048, T_d1] -> [1, 2048, T_haru]
        x = audio_embeds.float().transpose(0, 1).unsqueeze(0)
        x = F.interpolate(x, size=int(target_frames), mode="linear", align_corners=False)
        audio_embeds = x.squeeze(0).transpose(0, 1)
    return audio_embeds.to(torch.bfloat16).cpu()


def _build_question_obj(prompt_mod: Any, q_dict: dict[str, Any]) -> Any:
    qtype = q_dict["type"]
    if qtype == "choice":
        return prompt_mod.Choice(instructions=q_dict["instructions"], criteria=q_dict["criteria"])
    if qtype == "noul":
        return prompt_mod.Noul(instructions=q_dict["instructions"], criteria=q_dict.get("criteria"))
    if qtype == "score":
        return prompt_mod.Score(instructions=q_dict["instructions"], criteria=q_dict["criteria"])
    raise ValueError(f"Unsupported question type: {qtype!r}")


@torch.no_grad()
def score_d1_from_audio_embeds(
    d1_model: Any,
    tokenizer: Any,
    audio_embeds: torch.Tensor,
    q_dict: dict[str, Any],
) -> list[float]:
    """Run frozen `d1-Omni-2B` by injecting continuous `[T, 2048]` vectors into `<|audio|>` slots.

    Uses `d1`'s native `state_attention(model, state_len, question)` so attention patterns match
    `model.system_one(..., media=[audio])`.
    """
    prompt_mod, attn_mod = load_d1_modules(d1_model)
    device = next(d1_model.parameters()).device
    q_obj = _build_question_obj(prompt_mod, q_dict)

    t_frames = int(audio_embeds.shape[0])
    media_str = "<|vision_start|>" + ("<|audio|>" * t_frames) + "<|vision_end|>"
    bos = getattr(tokenizer, "bos_token", "") or ""
    prefix_str = prompt_mod.prefix_text(tokenizer, None, bos=bos, media=media_str)
    suffix_str = prompt_mod.suffix_text(tokenizer, q_obj, lead="<think></think>")

    prefix_ids = tokenizer.encode(prefix_str, add_special_tokens=False)
    suffix_ids = tokenizer.encode(suffix_str, add_special_tokens=False)
    full_ids = prefix_ids + suffix_ids
    ids = torch.tensor([full_ids], dtype=torch.long, device=device)

    audio_id = int(d1_model.config.audio_token_id)
    audio_pos = (ids[0, : len(prefix_ids)] == audio_id).nonzero(as_tuple=True)[0]
    if len(audio_pos) != t_frames:
        raise RuntimeError(f"Expected {t_frames} <|audio|> slots in prefix, found {len(audio_pos)}")

    inputs_embeds = d1_model.get_input_embeddings()(ids).clone()
    inputs_embeds[0, audio_pos] = audio_embeds.to(device=device, dtype=inputs_embeds.dtype)

    state_len = torch.tensor([len(prefix_ids)], dtype=torch.long, device=device)
    question_ids = torch.zeros((1, len(full_ids)), dtype=torch.long, device=device)
    question_ids[0, len(prefix_ids) :] = 1
    attn_mask = torch.ones((1, len(full_ids)), dtype=torch.long, device=device)

    with attn_mod.state_attention(d1_model, state_len, question_ids):
        out = d1_model.model.language_model(inputs_embeds=inputs_embeds, attention_mask=attn_mask, use_cache=False)
    h_last = out.last_hidden_state[0, -1]
    logits_all = d1_model.get_output_embeddings()(h_last).float()
    cal = getattr(getattr(d1_model, "engine", None), "calibration", None)
    probs = prompt_mod.readout(tokenizer, q_obj, logits_all, cal)
    return [float(p) for p in probs]


def _kl_div(p_student: list[float], p_teacher: list[float]) -> float:
    eps = 1e-7
    kl = 0.0
    for ps, pt in zip(p_student, p_teacher):
        pt_c = max(pt, eps)
        ps_c = max(ps, eps)
        kl += pt_c * math.log(pt_c / ps_c)
    return kl


def _stock_probs(d1_model: Any, wav_16k: np.ndarray, q_dict: dict[str, Any]) -> list[float]:
    resp = d1_model.system_one(None, {"q": q_dict}, media=[{"type": "audio", "audio": wav_16k, "sampling_rate": 16000}])
    ans = resp["answers"]["q"]
    if q_dict["type"] == "noul":
        py = float(ans["noul"])
        return [py, 1.0 - py]
    if q_dict["type"] == "choice":
        keys = list(q_dict["criteria"].keys())
        return [float(ans["probabilities"][k]) for k in keys]
    return [float(ans["probabilities"][str(i)]) for i in range(len(q_dict["criteria"]))]


@torch.no_grad()
def evaluate_bridge_vs_stock_d1(
    d1_model: Any,
    tokenizer: Any,
    eval_items: list[dict[str, Any]],
) -> dict[str, float]:
    """Compare `bridge_embeds` vs `stock d1-Omni-2B audio_encoder` on held-out clips.

    Each item in `eval_items` has:
      - `bridge_embeds`: `[T, 2048]` tensor from `Haru-4B -> Eagle3LayerTap`
      - `wav_16k`: 1D float32 numpy array (16 kHz)
      - `question`: d1 question dict (`type`, `instructions`, `criteria`)
      - `target_idx`: optional int ground-truth option index
    """
    if not eval_items:
        return {"n": 0.0, "agreement": 0.0, "mean_kl": 0.0, "bridge_acc": 0.0, "stock_acc": 0.0}

    agreements = 0
    kls: list[float] = []
    bridge_hits: list[float] = []
    stock_hits: list[float] = []

    for item in eval_items:
        q = item["question"]
        p_bridge = score_d1_from_audio_embeds(d1_model, tokenizer, item["bridge_embeds"], q)
        p_stock = _stock_probs(d1_model, item["wav_16k"], q)

        pred_b = max(range(len(p_bridge)), key=p_bridge.__getitem__)
        pred_s = max(range(len(p_stock)), key=p_stock.__getitem__)
        if pred_b == pred_s:
            agreements += 1
        kls.append(_kl_div(p_bridge, p_stock))

        tgt = item.get("target_idx")
        if tgt is not None:
            bridge_hits.append(1.0 if pred_b == int(tgt) else 0.0)
            stock_hits.append(1.0 if pred_s == int(tgt) else 0.0)

    n = len(eval_items)
    return {
        "n": float(n),
        "agreement": agreements / n,
        "mean_kl": sum(kls) / n,
        "bridge_acc": (sum(bridge_hits) / len(bridge_hits)) if bridge_hits else 0.0,
        "stock_acc": (sum(stock_hits) / len(stock_hits)) if stock_hits else 0.0,
    }
