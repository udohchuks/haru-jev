"""Live Haru-4B (LoRA) Full-Duplex + 8-Layer Eagle3LayerTap -> LiquidAI/d1-Omni-2B Trainer.

Phase 1A (Bridge Warmup):
  - Freeze Haru-4B; train 8-layer `Eagle3LayerTap` on `SmoothL1` against cached `d1-Omni-2B` audio targets.
Phase 1B (Joint Haru-4B LoRA + 8-Layer Bridge):
  - Inject LoRA adapters into `haru.lm`, `haru.user_audio_proj`, and `haru.model_audio_proj`
    (base weights, `codec.*`, and `head.*` remain 100% frozen).
  - Train jointly on:
      1. Haru 2-channel full-duplex loss: Text CE (`fp32` PAD/EOP) + JVP-free Flow Matching (`h=0, w=1`)
         with `loss_mask=0` on character cards, voice refs, and mid-call `<|im_start|>system` tool injections,
         and `loss_mask=1` on live 2-channel duplex frames (including Haru's spoken response after injection).
      2. Audio-space alignment loss: `SmoothL1(Eagle3LayerTap(Haru_8L), d1_audio_targets)`.
  - Monitor held-out unseen speakers by comparing `Haru-4B + Eagle3LayerTap -> frozen d1-Omni-2B`
    directly against `d1-Omni-2B`'s own stock audio encoder (`Agreement %`, `KL`, `SLURP`/`Expresso` Acc).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .bridge import Eagle3LayerTap, find_all_full_attention_layers
from .build_duplex_d1_data import (
    EOP_ID,
    EXPRESSO_EVAL_STYLES,
    PAD_ID,
    SLURP_EVAL_SCENARIOS,
)
from .d1_omni_eval import D1_OMNI_REPO, evaluate_bridge_vs_stock_d1

NIGERIAN_TOPIC_CRITERIA = {
    "device_settings": "Phone, app, computer, or headphone settings and troubleshooting",
    "navigation": "Directions, roads, streets, or travel navigation",
    "daily_life": "Everyday conversation, news, people, or general statements",
    "other": "Other specialized topic",
}


def assemble_call_sequence(
    rec: dict[str, Any],
    tokenizer: Any,
    *,
    max_seq_len: int = 512,
) -> dict[str, torch.Tensor]:
    """Assemble one Haru-4B training sequence from a unified `segments` record.

    Layout:
      1. Character Card (`model_mask=0, user_mask=0, loss_mask=0, align_mask=0`)
      2. Voice Ref (`model_mask=1, user_mask=0, loss_mask=0, align_mask=0`) if present
      3. Segments:
         - `duplex`: `user_mask=1`, `model_mask=1` (if 2-ch) else `0`, `loss_mask=1` (if 2-ch),
           `align_mask=1` on user-speech frames with valid `d1_audio_targets`
         - `system_inject`: `<|im_start|>system\\n{text}<|im_end|>\\n` (`masks=0, loss_mask=0, align_mask=0`)
    """
    toks_parts: list[torch.Tensor] = []
    u_lat_parts: list[torch.Tensor] = []
    m_lat_parts: list[torch.Tensor] = []
    m_mask_parts: list[torch.Tensor] = []
    u_mask_parts: list[torch.Tensor] = []
    loss_mask_parts: list[torch.Tensor] = []
    align_mask_parts: list[torch.Tensor] = []
    d1_tgt_parts: list[torch.Tensor] = []

    d1_dim = int(rec["d1_audio_targets"].shape[-1])
    has_model = rec.get("model_latents") is not None and rec.get("model_tokens") is not None

    def _add_text_block(text_str: str) -> None:
        raw = tokenizer.encode(text_str, add_special_tokens=False)
        ids = list(raw.ids) if hasattr(raw, "ids") else list(raw)
        if not ids:
            return
        n = len(ids)
        toks_parts.append(torch.tensor(ids, dtype=torch.long))
        u_lat_parts.append(torch.zeros((n, 64), dtype=torch.float32))
        m_lat_parts.append(torch.zeros((n, 64), dtype=torch.float32))
        m_mask_parts.append(torch.zeros(n, dtype=torch.float32))
        u_mask_parts.append(torch.zeros(n, dtype=torch.float32))
        loss_mask_parts.append(torch.zeros(n, dtype=torch.bool))
        align_mask_parts.append(torch.zeros(n, dtype=torch.bool))
        d1_tgt_parts.append(torch.zeros((n, d1_dim), dtype=torch.bfloat16))

    # 1. Character Card
    card = str(rec.get("system_prompt") or "")
    if card:
        if "<|im_start|>" not in card:
            card = f"<|im_start|>system\n{card}<|im_end|>\n"
        _add_text_block(card)

    # 2. Voice Reference (2-channel calls only)
    ref_lat = rec.get("ref_latents")
    if has_model and ref_lat is not None and ref_lat.shape[0] > 0:
        n_ref = min(int(ref_lat.shape[0]), 32)
        ref_toks = torch.full((n_ref,), PAD_ID, dtype=torch.long)
        ref_toks[-1] = EOP_ID
        toks_parts.append(ref_toks)
        u_lat_parts.append(torch.zeros((n_ref, 64), dtype=torch.float32))
        m_lat_parts.append(ref_lat[:n_ref].float())
        m_mask_parts.append(torch.ones(n_ref, dtype=torch.float32))
        u_mask_parts.append(torch.zeros(n_ref, dtype=torch.float32))
        loss_mask_parts.append(torch.zeros(n_ref, dtype=torch.bool))
        align_mask_parts.append(torch.zeros(n_ref, dtype=torch.bool))
        d1_tgt_parts.append(torch.zeros((n_ref, d1_dim), dtype=torch.bfloat16))

    # 3. Unified Segments (duplex spans + optional mid-call <|im_start|>system injections)
    u_all = rec["user_latents"].float()
    m_all = rec["model_latents"].float() if has_model else None
    t_all = rec["model_tokens"].long() if has_model else None
    d1_all = rec["d1_audio_targets"]
    user_audio_frames = int(rec.get("user_audio_frames", u_all.shape[0]))

    for seg in rec["segments"]:
        stype = seg["type"]
        if stype == "system_inject":
            inj_text = f"<|im_start|>system\n{seg['text']}\n<|im_end|>\n"
            _add_text_block(inj_text)
        elif stype == "duplex":
            s_f, e_f = int(seg["start_f"]), int(seg["end_f"])
            n = max(0, e_f - s_f)
            if n == 0:
                continue
            toks_parts.append(t_all[s_f:e_f] if has_model else torch.full((n,), PAD_ID, dtype=torch.long))
            u_lat_parts.append(u_all[s_f:e_f])
            m_lat_parts.append(m_all[s_f:e_f] if has_model else torch.zeros((n, 64), dtype=torch.float32))
            m_mask_parts.append(torch.ones(n, dtype=torch.float32) if has_model else torch.zeros(n, dtype=torch.float32))
            u_mask_parts.append(torch.ones(n, dtype=torch.float32))
            loss_mask_parts.append(torch.ones(n, dtype=torch.bool) if has_model else torch.zeros(n, dtype=torch.bool))

            a_mask = torch.zeros(n, dtype=torch.bool)
            valid_end = max(0, min(n, user_audio_frames - s_f))
            if valid_end > 0:
                a_mask[:valid_end] = True
            align_mask_parts.append(a_mask)
            d1_tgt_parts.append(d1_all[s_f:e_f])

    tokens = torch.cat(toks_parts, dim=0)[:max_seq_len]
    u_lat = torch.cat(u_lat_parts, dim=0)[:max_seq_len]
    m_lat = torch.cat(m_lat_parts, dim=0)[:max_seq_len]
    m_mask = torch.cat(m_mask_parts, dim=0)[:max_seq_len]
    u_mask = torch.cat(u_mask_parts, dim=0)[:max_seq_len]
    loss_mask = torch.cat(loss_mask_parts, dim=0)[:max_seq_len]
    align_mask = torch.cat(align_mask_parts, dim=0)[:max_seq_len]
    d1_tgt = torch.cat(d1_tgt_parts, dim=0)[:max_seq_len]

    return {
        "tokens": tokens,
        "user_latents": u_lat,
        "model_latents": m_lat,
        "model_mask": m_mask,
        "user_mask": u_mask,
        "loss_mask": loss_mask,
        "align_mask": align_mask,
        "d1_targets": d1_tgt,
    }


class DuplexD1Dataset(Dataset):
    """LRU shard-cached dataset reading `/vol/data/manifest.jsonl` + `shards/*.pt`."""

    def __init__(self, data_dir: Path, split: str, *, max_cached_shards: int = 4):
        self.data_dir = Path(data_dir)
        self.meta: list[dict[str, Any]] = []
        for line in open(self.data_dir / "manifest.jsonl", encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") == split:
                self.meta.append(row)
        self._cache: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
        self._max_cache = max_cached_shards

    def _load_shard(self, rel_path: str) -> list[dict[str, Any]]:
        if rel_path in self._cache:
            self._cache.move_to_end(rel_path)
            return self._cache[rel_path]
        while len(self._cache) >= self._max_cache:
            self._cache.popitem(last=False)
        recs = torch.load(self.data_dir / rel_path, map_location="cpu", weights_only=False)
        self._cache[rel_path] = recs
        return recs

    def __len__(self) -> int:
        return len(self.meta)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        m = self.meta[idx]
        shard = self._load_shard(m["shard"])
        return shard[int(m["idx"])]


def compute_haru_duplex_losses(
    haru: Any,
    hidden: torch.Tensor,
    tokens: torch.Tensor,
    model_latents: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    fm_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Compute verified Haru-4B full-duplex losses on `loss_mask == 1` frames.

    1. Text CE with `PAD=248076` and `EOP=248071` logits recomputed in pure `float32`.
    2. JVP-free Flow Matching (`h=0.0, w=1.0`) through frozen `haru.head.velocity(...)`.
    """
    device = hidden.device
    dtype = hidden.dtype
    # Shift by 1: hidden[t] predicts tokens[t+1] and model_latents[t+1]
    h_prev = hidden[:, :-1]  # [B, L-1, H]
    tgt_tok = tokens[:, 1:]  # [B, L-1]
    tgt_lat = model_latents[:, 1:]  # [B, L-1, 64]
    valid = loss_mask[:, 1:] & loss_mask[:, :-1]  # [B, L-1]

    if not valid.any():
        zero = torch.zeros((), device=device, dtype=torch.float32)
        return zero, zero, {"eop_tp": 0.0, "eop_fp": 0.0, "eop_fn": 0.0}

    h_sel = h_prev[valid]  # [N, H]
    tok_sel = tgt_tok[valid]  # [N]
    lat_sel = tgt_lat[valid]  # [N, 64]

    # 1. Text CE with fp32 PAD/EOP overwrite
    logits = haru.logits(h_sel).float()  # [N, V]
    emb_w = haru.lm.embed_tokens.weight
    ctrl_ids = torch.tensor([PAD_ID, EOP_ID], dtype=torch.long, device=device)
    ctrl_logits = h_sel.float() @ emb_w[ctrl_ids].float().T
    logits[:, PAD_ID] = ctrl_logits[:, 0]
    logits[:, EOP_ID] = ctrl_logits[:, 1]
    loss_text = F.cross_entropy(logits, tok_sel)

    with torch.no_grad():
        preds = logits.argmax(dim=-1)
        eop_tp = float(((preds == EOP_ID) & (tok_sel == EOP_ID)).sum().item())
        eop_fp = float(((preds == EOP_ID) & (tok_sel != EOP_ID)).sum().item())
        eop_fn = float(((preds != EOP_ID) & (tok_sel == EOP_ID)).sum().item())

    # 2. JVP-free Flow Matching loss (h=0.0, w=1.0) through frozen MeanFlowHead
    z1 = haru.scale_latents(lat_sel).to(dtype)  # [N, 64]
    z0 = torch.randn_like(z1)
    t_val = random.uniform(0.05, 0.95)
    zt = (1.0 - t_val) * z0 + t_val * z1
    cond = haru.head.cond_proj(h_sel.to(dtype))
    guidance = torch.ones(z1.shape[0], device=device, dtype=dtype)
    pred_v = haru.head.velocity(zt, cond, t=t_val, h=0.0, guidance=guidance)
    loss_fm = F.mse_loss(pred_v.float(), (z1 - z0).float()) * float(fm_weight)

    return loss_text, loss_fm, {"eop_tp": eop_tp, "eop_fp": eop_fp, "eop_fn": eop_fn}


def _attach_haru_loras(haru: Any, lora_r: int = 16) -> None:
    """Attach separate LoRA adapters to `haru.lm`, `haru.user_audio_proj`, and `haru.model_audio_proj`."""
    from peft import LoraConfig, inject_adapter_in_model

    for p in haru.parameters():
        p.requires_grad_(False)

    lm_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    proj_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        target_modules=["fc1", "fc2"],
    )
    inject_adapter_in_model(lm_cfg, haru.lm)
    inject_adapter_in_model(proj_cfg, haru.user_audio_proj)
    inject_adapter_in_model(proj_cfg, haru.model_audio_proj)
    if hasattr(haru.lm, "gradient_checkpointing_enable"):
        haru.lm.gradient_checkpointing_enable()


def _forward_haru_with_taps(
    haru: Any,
    layer_indices: tuple[int, ...],
    seq: dict[str, torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    tokens = seq["tokens"].unsqueeze(0).to(device)
    u_lat = seq["user_latents"].unsqueeze(0).to(device=device, dtype=dtype)
    m_lat = seq["model_latents"].unsqueeze(0).to(device=device, dtype=dtype)
    m_mask = seq["model_mask"].unsqueeze(0).to(device=device, dtype=dtype)
    u_mask = seq["user_mask"].unsqueeze(0).to(device=device, dtype=dtype)

    captured: dict[int, torch.Tensor] = {}
    hooks = []
    for li in layer_indices:

        def _mk(idx: int):
            def _h(_m, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[idx] = h  # keep grad graph live in Phase 1B!

            return _h

        hooks.append(haru.lm.layers[li].register_forward_hook(_mk(li)))

    try:
        x = haru.embed(tokens, m_lat, u_lat, m_mask, u_mask)
        out = haru.lm(inputs_embeds=x, use_cache=False)
        hidden = out.last_hidden_state
    finally:
        for hk in hooks:
            hk.remove()

    tapped = tuple(captured[li] for li in layer_indices)
    return hidden, tapped


def _build_eval_question(rec: dict[str, Any]) -> tuple[dict[str, Any], int | None] | None:
    el = rec.get("eval_label")
    if not el:
        return None
    task = el.get("task")
    if task == "slurp_scenario":
        keys = list(SLURP_EVAL_SCENARIOS.keys())
        tgt = keys.index(el["scenario"]) if el["scenario"] in keys else keys.index("other")
        return {
            "type": "choice",
            "instructions": "Which assistant tool category best matches the user's spoken request?",
            "criteria": SLURP_EVAL_SCENARIOS,
        }, tgt
    if task == "expresso_style":
        keys = list(EXPRESSO_EVAL_STYLES.keys())
        if el["style"] not in keys:
            return None
        return {
            "type": "choice",
            "instructions": "Which speaking tone or style best describes the speaker's voice?",
            "criteria": EXPRESSO_EVAL_STYLES,
        }, keys.index(el["style"])
    if task == "nigerian_en_topic":
        return {
            "type": "choice",
            "instructions": "Which topic best fits what the speaker said?",
            "criteria": NIGERIAN_TOPIC_CRITERIA,
        }, None
    return None


@torch.no_grad()
def evaluate_validation(
    haru: Any,
    bridge: Eagle3LayerTap,
    layer_indices: tuple[int, ...],
    val_ds: DuplexD1Dataset,
    data_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    *,
    max_d1_eval_items: int = 40,
) -> dict[str, float]:
    """Evaluate duplex health + SmoothL1 + live Bridge-vs-Stock `d1-Omni-2B` comparison."""
    haru.eval()
    bridge.eval()

    align_losses: list[float] = []
    text_losses: list[float] = []
    fm_losses: list[float] = []
    eop_tp = eop_fp = eop_fn = 0.0
    d1_eval_by_source: dict[str, list[dict[str, Any]]] = {}
    per_source_cap = max(4, max_d1_eval_items // 3)

    for idx in range(len(val_ds)):
        rec = val_ds[idx]
        seq = assemble_call_sequence(rec, haru.tokenizer)
        hidden, tapped = _forward_haru_with_taps(haru, layer_indices, seq, device, dtype)

        align_mask = seq["align_mask"].unsqueeze(0).to(device)
        d1_tgt = seq["d1_targets"].unsqueeze(0).to(device)
        e_bridge = bridge(tapped)  # [1, L, 2048]
        if align_mask.any():
            al = F.smooth_l1_loss(e_bridge[align_mask].float(), d1_tgt[align_mask].float())
            align_losses.append(float(al.item()))

        loss_mask = seq["loss_mask"].unsqueeze(0).to(device)
        if loss_mask.any():
            lt, lfm, eop = compute_haru_duplex_losses(
                haru,
                hidden,
                seq["tokens"].unsqueeze(0).to(device),
                seq["model_latents"].unsqueeze(0).to(device=device, dtype=dtype),
                loss_mask,
            )
            text_losses.append(float(lt.item()))
            fm_losses.append(float(lfm.item()))
            eop_tp += eop["eop_tp"]
            eop_fp += eop["eop_fp"]
            eop_fn += eop["eop_fn"]

        # Stratified collection across SLURP, Expresso, and Nigerian English for d1 eval
        src = str(rec.get("source", "other"))
        bucket = d1_eval_by_source.setdefault(src, [])
        if rec.get("eval_wav") and len(bucket) < per_source_cap:
            q_pair = _build_eval_question(rec)
            if q_pair is not None and align_mask.any():
                q_dict, tgt_idx = q_pair
                wav_16k, _ = sf.read(data_dir / rec["eval_wav"], dtype="float32")
                bucket.append(
                    {
                        "bridge_embeds": e_bridge[align_mask].detach().cpu(),
                        "wav_16k": wav_16k,
                        "question": q_dict,
                        "target_idx": tgt_idx,
                    }
                )

    d1_eval_items = [item for bucket in d1_eval_by_source.values() for item in bucket][:max_d1_eval_items]

    eop_f1 = (2.0 * eop_tp) / max(1.0, 2.0 * eop_tp + eop_fp + eop_fn)
    metrics: dict[str, float] = {
        "val_align_smooth_l1": sum(align_losses) / max(1, len(align_losses)),
        "val_text_ce": sum(text_losses) / max(1, len(text_losses)),
        "val_fm_mse": sum(fm_losses) / max(1, len(fm_losses)),
        "val_eop_f1": eop_f1,
    }

    # Temporarily load frozen d1-Omni-2B on GPU to measure Bridge vs Stock Audio Encoder directly
    if d1_eval_items:
        from transformers import AutoModel, AutoTokenizer

        torch.cuda.empty_cache()
        d1 = AutoModel.from_pretrained(D1_OMNI_REPO, trust_remote_code=True, dtype=torch.bfloat16).to(device).eval()
        d1_tok = AutoTokenizer.from_pretrained(D1_OMNI_REPO, trust_remote_code=True)
        d1_m = evaluate_bridge_vs_stock_d1(d1, d1_tok, d1_eval_items)
        metrics.update({f"d1_{k}": v for k, v in d1_m.items()})
        del d1, d1_tok
        gc.collect()
        torch.cuda.empty_cache()

    return metrics


def _make_tb_writer(tb_dir: Path) -> Any:
    try:
        from torch.utils.tensorboard import SummaryWriter

        tb_dir.mkdir(parents=True, exist_ok=True)
        return SummaryWriter(log_dir=str(tb_dir))
    except Exception:
        return None


def _grad_norm(params: list[torch.nn.Parameter]) -> float:
    sq = 0.0
    for p in params:
        if p.grad is not None:
            g = p.grad.detach().float()
            sq += float((g * g).sum().item())
    return math.sqrt(sq)


def _log_dict(writer: Any, prefix: str, metrics: dict[str, Any], step: int) -> None:
    if writer is None:
        return
    for k, v in metrics.items():
        if isinstance(v, (int, float)) and math.isfinite(float(v)):
            writer.add_scalar(f"{prefix}/{k}", float(v), step)
    writer.flush()


def _save_resume_state(
    out_dir: Path,
    *,
    phase: str,
    epoch: int,
    step_in_epoch: int,
    global_step: int,
    best_align: float,
    history: list[dict[str, Any]],
    bridge: Eagle3LayerTap,
    haru: Any,
    optimizer: torch.optim.Optimizer,
    on_commit: Callable[[], None] | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    lora_state = {k: v.detach().cpu() for k, v in haru.state_dict().items() if "lora_" in k}
    payload = {
        "phase": phase,
        "epoch": int(epoch),
        "step_in_epoch": int(step_in_epoch),
        "global_step": int(global_step),
        "best_align": float(best_align),
        "history": history,
        "bridge": {k: v.detach().cpu() for k, v in bridge.state_dict().items()},
        "haru_lora": lora_state,
        "optimizer": optimizer.state_dict(),
    }
    tmp = out_dir / "resume_state.pt.tmp"
    dst = out_dir / "resume_state.pt"
    torch.save(payload, tmp)
    os.replace(tmp, dst)
    if on_commit is not None:
        on_commit()


def _save_checkpoint(
    haru: Any,
    bridge: Eagle3LayerTap,
    out_dir: Path,
    metrics: dict[str, Any],
    on_commit: Callable[[], None] | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "eagle_bridge": bridge.state_dict(),
            "layer_indices": bridge.layer_indices,
        },
        out_dir / "eagle_bridge_8L.pt",
    )
    lora_state = {k: v.detach().cpu() for k, v in haru.state_dict().items() if "lora_" in k}
    if lora_state:
        torch.save(lora_state, out_dir / "haru_lora.pt")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if on_commit is not None:
        on_commit()


def main(on_commit: Callable[[], None] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train Haru-4B LoRA + 8-Layer Eagle3LayerTap -> d1-Omni-2B")
    parser.add_argument("--data-dir", default="/vol/data")
    parser.add_argument("--out-dir", default="/vol/checkpoints/haru_d1_duplex")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--epochs-1a", type=int, default=1, help="Phase 1A bridge-only warmup epochs")
    parser.add_argument("--epochs-1b", type=int, default=2, help="Phase 1B joint Haru-4B LoRA + bridge epochs")
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr-bridge-1a", type=float, default=5e-4)
    parser.add_argument("--lr-bridge-1b", type=float, default=2e-4)
    parser.add_argument("--lr-haru-1b", type=float, default=5e-5)
    parser.add_argument("--lambda-align", type=float, default=200.0)
    parser.add_argument("--lambda-fm", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=400, help="Save resume_state.pt + commit volume every N samples")
    parser.add_argument("--max-d1-eval", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    writer = _make_tb_writer(out_dir / "tb")
    train_ds = DuplexD1Dataset(data_dir, "train")
    val_ds = DuplexD1Dataset(data_dir, "val")
    print(f"[train] Loaded train={len(train_ds)} val={len(val_ds)} calls from {data_dir}", flush=True)

    from haru import HaruModel

    haru = HaruModel.from_pretrained("higurashi-ai/Haru-4B", device=device)
    for p in haru.parameters():
        p.requires_grad_(False)
    haru.eval()

    layer_indices = find_all_full_attention_layers(haru.lm)
    print(f"[train] Tapping all {len(layer_indices)} Full-Attention layers: {layer_indices}", flush=True)
    lm_cfg = getattr(haru.config, "lm", None)
    haru_h = int(lm_cfg["hidden_size"]) if isinstance(lm_cfg, dict) else int(getattr(lm_cfg, "hidden_size", 2560))
    bridge = Eagle3LayerTap(
        haru_hidden_size=haru_h,
        jeva_hidden_size=2048,
        mid_dim=2048,
        layer_indices=layer_indices,
    ).to(device=device, dtype=dtype)

    # Check for existing resume_state.pt (survives Modal preemptions cleanly!)
    resume_path = out_dir / "resume_state.pt"
    resume = torch.load(resume_path, map_location="cpu", weights_only=False) if resume_path.is_file() else None
    if resume is not None:
        bridge.load_state_dict(resume["bridge"], strict=True)
        print(
            f"[train] RESUMING from {resume_path}: phase={resume['phase']} "
            f"epoch={resume['epoch']} step_in_epoch={resume['step_in_epoch']} global_step={resume['global_step']}",
            flush=True,
        )
    else:
        # Step 0: Fit per-channel mean/std across all 8 layers on up to 64 train clips
        n_stats = min(len(train_ds), 64)
        stats_batches = []
        with torch.no_grad():
            for i in range(n_stats):
                seq = assemble_call_sequence(train_ds[i], haru.tokenizer)
                _, tapped = _forward_haru_with_taps(haru, layer_indices, seq, device, dtype)
                stats_batches.append(
                    {
                        "layer_states": tuple(t.cpu() for t in tapped),
                        "audio_mask": seq["align_mask"].unsqueeze(0),
                    }
                )
        bridge.fit_channel_stats(stats_batches)
        del stats_batches
        print(f"[train] Fitted 8-layer per-channel stats on {n_stats} clips.", flush=True)

    global_step = int(resume["global_step"]) if resume is not None else 0
    best_align = float(resume["best_align"]) if resume is not None else float("inf")
    history: list[dict[str, Any]] = list(resume["history"]) if resume is not None else []
    resumed_phase = str(resume["phase"]) if resume is not None else "1A"

    # Phase 1A: Freeze Haru-4B, warm up Eagle3LayerTap on SmoothL1
    if resumed_phase == "1A":
        opt_1a = torch.optim.AdamW(bridge.parameters(), lr=args.lr_bridge_1a, weight_decay=0.01)
        start_ep_1a = int(resume["epoch"]) if resume is not None else 1
        start_step_1a = int(resume["step_in_epoch"]) if resume is not None else 0
        if resume is not None and "optimizer" in resume:
            opt_1a.load_state_dict(resume["optimizer"])

        for ep in range(start_ep_1a, args.epochs_1a + 1):
            bridge.train()
            order = list(range(len(train_ds)))
            random.Random(args.seed + ep).shuffle(order)
            opt_1a.zero_grad(set_to_none=True)
            run_loss, steps = 0.0, 0
            skip_n = start_step_1a if ep == start_ep_1a else 0
            for step_i, idx in enumerate(order, start=1):
                if step_i <= skip_n:
                    continue
                seq = assemble_call_sequence(train_ds[idx], haru.tokenizer)
                align_mask = seq["align_mask"].unsqueeze(0).to(device)
                if not align_mask.any():
                    continue
                with torch.no_grad():
                    _, tapped = _forward_haru_with_taps(haru, layer_indices, seq, device, dtype)
                e_bridge = bridge(tuple(t.detach() for t in tapped))
                d1_tgt = seq["d1_targets"].unsqueeze(0).to(device)
                loss = F.smooth_l1_loss(e_bridge[align_mask].float(), d1_tgt[align_mask].float())
                (loss / args.grad_accum).backward()
                if step_i % args.grad_accum == 0 or step_i == len(order):
                    gn = _grad_norm(list(bridge.parameters()))
                    torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
                    opt_1a.step()
                    opt_1a.zero_grad(set_to_none=True)
                    global_step += 1
                    _log_dict(
                        writer,
                        "phase1a",
                        {
                            "align_smooth_l1": float(loss.item()),
                            "grad_norm_bridge": gn,
                            "bridge_out_scale": float(bridge.out_scale.detach().float().item()),
                        },
                        global_step,
                    )
                run_loss += float(loss.item())
                steps += 1
                if step_i % args.log_every == 0 or step_i == len(order):
                    print(f"[Phase1A Ep{ep}] {step_i}/{len(order)} | align_smooth_l1={loss.item():.5f}", flush=True)
                if step_i % args.save_every == 0:
                    _save_resume_state(
                        out_dir,
                        phase="1A",
                        epoch=ep,
                        step_in_epoch=step_i,
                        global_step=global_step,
                        best_align=best_align,
                        history=history,
                        bridge=bridge,
                        haru=haru,
                        optimizer=opt_1a,
                        on_commit=on_commit,
                    )
            print(f"[Phase1A Ep{ep}] mean_align_smooth_l1={run_loss / max(1, steps):.5f}", flush=True)

        val_1a = evaluate_validation(haru, bridge, layer_indices, val_ds, data_dir, device, dtype, max_d1_eval_items=args.max_d1_eval)
        _log_dict(writer, "val", val_1a, global_step)
        print(f"[Phase1A Val] {json.dumps(val_1a, indent=2)}", flush=True)
        best_align = min(best_align, val_1a["val_align_smooth_l1"])
        history.append({"phase": "1A", "val": val_1a})
        _save_checkpoint(haru, bridge, out_dir, {"history": history, "best_val": val_1a}, on_commit=on_commit)
        resume = None  # Transition cleanly into Phase 1B Ep 1

    # Phase 1B: Unfreeze Haru-4B LoRA + Eagle3LayerTap, train jointly on Duplex + SmoothL1
    _attach_haru_loras(haru, lora_r=args.lora_r)
    if resume is not None and resume.get("haru_lora"):
        missing, unexpected = haru.load_state_dict(resume["haru_lora"], strict=False)
        print(f"[Phase1B] Restored Haru LoRA weights ({len(resume['haru_lora'])} tensors)", flush=True)

    haru_lora_params = [p for p in haru.parameters() if p.requires_grad]
    trainable_all = list(bridge.parameters()) + haru_lora_params
    print(
        f"[Phase1B] Trainable: Haru LoRA={sum(p.numel() for p in haru_lora_params)/1e6:.2f}M, "
        f"Bridge={sum(p.numel() for p in bridge.parameters())/1e6:.2f}M",
        flush=True,
    )
    opt_1b = torch.optim.AdamW(
        [
            {"params": list(bridge.parameters()), "lr": args.lr_bridge_1b, "weight_decay": 0.01},
            {"params": haru_lora_params, "lr": args.lr_haru_1b, "weight_decay": 0.01},
        ]
    )
    start_ep_1b = int(resume["epoch"]) if (resume is not None and resume["phase"] == "1B") else 1
    start_step_1b = int(resume["step_in_epoch"]) if (resume is not None and resume["phase"] == "1B") else 0
    if resume is not None and resume["phase"] == "1B" and "optimizer" in resume:
        opt_1b.load_state_dict(resume["optimizer"])
    else:
        # Save clean Phase 1B start state so a preemption never re-runs Phase 1A
        _save_resume_state(
            out_dir,
            phase="1B",
            epoch=1,
            step_in_epoch=0,
            global_step=global_step,
            best_align=best_align,
            history=history,
            bridge=bridge,
            haru=haru,
            optimizer=opt_1b,
            on_commit=on_commit,
        )

    for ep in range(start_ep_1b, args.epochs_1b + 1):
        haru.train()
        haru.codec.eval()
        haru.head.eval()
        bridge.train()
        order = list(range(len(train_ds)))
        random.Random(args.seed + 100 + ep).shuffle(order)
        opt_1b.zero_grad(set_to_none=True)
        skip_n = start_step_1b if ep == start_ep_1b else 0

        for step_i, idx in enumerate(order, start=1):
            if step_i <= skip_n:
                continue
            seq = assemble_call_sequence(train_ds[idx], haru.tokenizer)
            hidden, tapped = _forward_haru_with_taps(haru, layer_indices, seq, device, dtype)

            total_loss = torch.zeros((), device=device, dtype=torch.float32)
            l_align_val = 0.0
            align_mask = seq["align_mask"].unsqueeze(0).to(device)
            if align_mask.any():
                e_bridge = bridge(tapped)
                d1_tgt = seq["d1_targets"].unsqueeze(0).to(device)
                l_align = F.smooth_l1_loss(e_bridge[align_mask].float(), d1_tgt[align_mask].float())
                total_loss = total_loss + args.lambda_align * l_align
                l_align_val = float(l_align.item())

            l_txt_val, l_fm_val = 0.0, 0.0
            loss_mask = seq["loss_mask"].unsqueeze(0).to(device)
            if loss_mask.any():
                l_txt, l_fm, _ = compute_haru_duplex_losses(
                    haru,
                    hidden,
                    seq["tokens"].unsqueeze(0).to(device),
                    seq["model_latents"].unsqueeze(0).to(device=device, dtype=dtype),
                    loss_mask,
                    fm_weight=args.lambda_fm,
                )
                total_loss = total_loss + l_txt + l_fm
                l_txt_val, l_fm_val = float(l_txt.item()), float(l_fm.item())

            if total_loss.requires_grad:
                (total_loss / args.grad_accum).backward()

            if step_i % args.grad_accum == 0 or step_i == len(order):
                gn_b = _grad_norm(list(bridge.parameters()))
                gn_h = _grad_norm(haru_lora_params)
                torch.nn.utils.clip_grad_norm_(trainable_all, 1.0)
                opt_1b.step()
                opt_1b.zero_grad(set_to_none=True)
                global_step += 1
                vram_gb = (torch.cuda.memory_allocated() / 1e9) if device.type == "cuda" else 0.0
                _log_dict(
                    writer,
                    "phase1b",
                    {
                        "total_loss": float(total_loss.item()),
                        "align_smooth_l1": l_align_val,
                        "text_ce": l_txt_val,
                        "fm_mse": l_fm_val,
                        "grad_norm_bridge": gn_b,
                        "grad_norm_haru_lora": gn_h,
                        "bridge_out_scale": float(bridge.out_scale.detach().float().item()),
                        "vram_gb": vram_gb,
                    },
                    global_step,
                )

            if step_i % args.log_every == 0 or step_i == len(order):
                print(
                    f"[Phase1B Ep{ep}] {step_i}/{len(order)} | align={l_align_val:.5f} "
                    f"| txt_ce={l_txt_val:.3f} | fm={l_fm_val:.3f}",
                    flush=True,
                )
            if step_i % args.save_every == 0:
                _save_resume_state(
                    out_dir,
                    phase="1B",
                    epoch=ep,
                    step_in_epoch=step_i,
                    global_step=global_step,
                    best_align=best_align,
                    history=history,
                    bridge=bridge,
                    haru=haru,
                    optimizer=opt_1b,
                    on_commit=on_commit,
                )

        val_m = evaluate_validation(haru, bridge, layer_indices, val_ds, data_dir, device, dtype, max_d1_eval_items=args.max_d1_eval)
        _log_dict(writer, "val", val_m, global_step)
        print(f"[Phase1B Ep{ep} Val] {json.dumps(val_m, indent=2)}", flush=True)
        history.append({"phase": f"1B_ep{ep}", "val": val_m})
        if val_m["val_align_smooth_l1"] <= best_align:
            best_align = val_m["val_align_smooth_l1"]
            _save_checkpoint(haru, bridge, out_dir, {"history": history, "best_val": val_m}, on_commit=on_commit)
        _save_resume_state(
            out_dir,
            phase="1B",
            epoch=ep + 1,
            step_in_epoch=0,
            global_step=global_step,
            best_align=best_align,
            history=history,
            bridge=bridge,
            haru=haru,
            optimizer=opt_1b,
            on_commit=on_commit,
        )

    if writer is not None:
        writer.close()
    print(f"[train] Finished! Best checkpoint saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
