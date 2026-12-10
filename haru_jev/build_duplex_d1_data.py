"""Offline 2-Channel Duplex + African English + d1-Omni-2B Audio Target Builder.

Builds resumable shards on Modal Volume (`/vol/data`) containing:
- `user_latents [T, 64]` fp16 (VibeVoiceCodec @ 7.5 Hz)
- `model_latents [T, 64]` fp16 (None for listening-only 1-ch clips)
- `model_tokens [T]` int32 (chunk-aligned EOP=248071 / text / PAD=248076)
- `ref_latents [R, 64]` fp16 (voice reference for 2-channel calls)
- `d1_audio_targets [T, 2048]` bf16 (frozen `d1-Omni-2B.get_audio_features()` resampled to T)
- `segments`: unified list of `{"type": "duplex", "start_f", "end_f"}` and optional
  `{"type": "system_inject", "text": "Tool result (...): ..."}` blocks.

Sources (all verified open on Hugging Face + local Haru `lockstep()`):
1. `intronhealth/afrispeech-dialog` (pan-African English dialogues, 42 train / 7 val files)
2. `benjaminogbonna/nigerian_accented_english_dataset` (speaker-disjoint train/val)
3. `edinburghcstr/ami` `ihm` (true 2-channel human duplex with real overlaps)
4. `ylacombe/expresso` (expressive English + ground-truth style eval labels)
5. `marcel-gohsen/slurp` + Haru `DuplexSession` (real human user turns + mid-call `<|im_start|>system`
   tool-result injection + held-out SLURP intent eval)
6. Haru `lockstep()` English duplex self-replay (anchor against duplex forgetting)
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import random
import re
from collections import defaultdict
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from .d1_omni_eval import D1_OMNI_REPO, extract_d1_audio_targets

SAMPLE_RATE_HARU = 24_000
SAMPLE_RATE_D1 = 16_000
FRAME_SAMPLES = 3_200  # 7.5 Hz (133.3 ms)
FRAME_S = FRAME_SAMPLES / SAMPLE_RATE_HARU
PAD_ID = 248076
EOP_ID = 248071

_NAMES = ["Chidi", "Amina", "Sarah", "Tunde", "David", "Ngozi", "Kofi", "Priya", "Daniel", "Zainab"]
_TIMES = ["7:15 AM", "8:30 AM", "10:00 AM", "11:45 AM", "1:30 PM", "2:45 PM", "4:00 PM", "6:15 PM", "8:00 PM"]
_MEETINGS = ["Product Sync", "Design Review", "Standup", "Client Call", "Sprint Planning", "Dentist Appointment"]
_CONDITIONS = ["partly cloudy", "sunny and warm", "clear skies", "light showers", "breezy and mild", "humid"]
_CITIES = ["Lagos", "Abuja", "Nairobi", "Accra", "London", "Johannesburg"]
_TRACKS = ["Afrobeats Chill", "Morning Jazz", "Focus Flow", "Classic Soul", "Lagos Nights"]
_LIST_ITEMS = ["milk and eggs", "coffee beans", "rice and tomatoes", "phone charger", "notebooks"]


def sample_dynamic_tool_result(scenario: str, rng: random.Random) -> tuple[str, str]:
    """Generate a unique `(system_tool_note, haru_spoken_answer)` pair with randomized facts & 20% error/conflict cases."""
    name = rng.choice(_NAMES)
    t1, t2 = rng.sample(_TIMES, 2)
    is_issue = rng.random() < 0.20

    if scenario == "calendar":
        mtg = rng.choice(_MEETINGS)
        if is_issue:
            return (
                f"calendar_set: Conflict at {t1} with {mtg}; {t2} is open.",
                f"Looks like {t1} clashes with your {mtg}, but {t2} is open—want me to book that instead?",
            )
        if rng.random() < 0.5:
            return (
                f"calendar_set: Added '{mtg}' with {name} for tomorrow at {t1}.",
                f"Got it, I've added {mtg} with {name} to your calendar for tomorrow at {t1}.",
            )
        return (
            f"calendar_query: You have 2 events today—{mtg} at {t1} and a call with {name} at {t2}.",
            f"You've got two things today: {mtg} at {t1}, and a call with {name} at {t2}.",
        )
    if scenario == "alarm":
        if is_issue:
            return (
                f"alarm_remove: No active alarm found for {t1}; closest alarm is at {t2}.",
                f"I didn't find an alarm set for {t1}, though you do have one at {t2}—should I cancel that one?",
            )
        return (
            f"alarm_set: Alarm scheduled for {t1}.",
            f"All set, your alarm is scheduled for {t1}.",
        )
    if scenario == "weather":
        temp = rng.randint(18, 35)
        rain = rng.choice([10, 20, 40, 65, 80])
        cond = rng.choice(_CONDITIONS)
        city = rng.choice(_CITIES)
        return (
            f"weather_query: {city} is {cond}, {temp}°C, {rain}% chance of rain.",
            f"In {city} it's {cond} and {temp} degrees right now, with a {rain} percent chance of rain.",
        )
    if scenario == "transport":
        eta = rng.randint(2, 14)
        fare = rng.randint(8, 38)
        if is_issue:
            return (
                f"transport_taxi: High demand nearby; earliest pickup is in {eta} minutes at ${fare}.",
                f"Demand is a bit high right now—the earliest pickup is in {eta} minutes for about {fare} dollars. Should I confirm it?",
            )
        return (
            f"transport_taxi: Ride booked with {name}, arriving in {eta} minutes, estimated fare ${fare}.",
            f"Your ride is booked! {name} is on the way and will arrive in {eta} minutes, around {fare} dollars.",
        )
    if scenario == "play":
        track = rng.choice(_TRACKS)
        return (
            f"play_music: Now playing '{track}' at 60% volume.",
            f"Sure thing, I've started playing {track} for you now.",
        )
    if scenario == "email":
        cnt = rng.randint(1, 7)
        if is_issue:
            return (
                f"email_send: Delivery failed—no email address saved for {name}.",
                f"I couldn't send that yet because I don't have an email address saved for {name}.",
            )
        return (
            f"email_query: {cnt} unread emails; latest is from {name} about {rng.choice(_MEETINGS)}.",
            f"You have {cnt} unread emails, and the latest one is from {name} about {rng.choice(_MEETINGS)}.",
        )
    if scenario == "lists":
        items = rng.choice(_LIST_ITEMS)
        return (
            f"lists_add: Added {items} to your shopping list ({rng.randint(3, 12)} items total).",
            f"Done, I've added {items} to your shopping list.",
        )
    if is_issue:
        return (
            f"assistant_action: Service timed out after {rng.randint(3, 8)} seconds; retry available.",
            "Sorry about that, the service timed out—want me to give it another try?",
        )
    return (
        f"assistant_action: Completed request for {name} at {t1}.",
        f"All done—I've taken care of that request for {name}.",
    )


def generate_deepseek_tool_triple(
    client: Any,
    user_transcript: str,
    intent: str,
    is_issue: bool,
) -> tuple[str, str, str] | None:
    """Ask DeepSeek (`deepseek-chat`) for `(filler, tool_result, spoken_answer)` tailored to the exact user utterance."""
    outcome = (
        "a realistic failure, conflict, or missing-info error (and offer a helpful next step)"
        if is_issue
        else "a realistic successful tool execution with concrete facts (times, numbers, names, or status)"
    )
    prompt = (
        f"User said: {user_transcript!r}\n"
        f"Detected tool intent: {intent}\n"
        f"Generate {outcome}.\n"
        "Return strict JSON with exactly 3 short keys:\n"
        '  "filler": short natural 4-10 word spoken acknowledgment while tool runs,\n'
        '  "tool_result": concise 1-line backend tool output starting with "<intent>: ...",\n'
        '  "spoken_answer": natural 1-2 sentence spoken reply communicating the exact facts in tool_result (no markdown/tags).\n'
    )
    try:
        resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "You generate realistic voice-assistant tool-call dialogues as strict JSON."},
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.8,
            max_tokens=180,
            timeout=15.0,
        )
        data = json.loads(resp.choices[0].message.content or "{}")
        filler = str(data.get("filler") or "").strip()
        tool_result = str(data.get("tool_result") or "").strip()
        spoken = str(data.get("spoken_answer") or "").strip()
        if filler and tool_result and spoken:
            return filler, tool_result, spoken
    except Exception:
        return None
    return None

SLURP_EVAL_SCENARIOS = {
    "calendar": "Calendar events, scheduling, or meetings",
    "alarm": "Setting, checking, or cancelling alarms",
    "weather": "Weather forecast, rain, or temperature",
    "transport": "Taxis, trains, traffic, or directions",
    "play": "Playing music, podcasts, radio, or audiobooks",
    "email": "Reading, sending, or checking emails",
    "lists": "Shopping lists, to-do lists, or notes",
    "other": "Any other request not listed above",
}

EXPRESSO_EVAL_STYLES = {
    "default": "Normal neutral conversational tone",
    "happy": "Happy, cheerful, or upbeat tone",
    "confused": "Confused, puzzled, or questioning tone",
    "laughing": "Laughing or amused tone",
    "whisper": "Quiet whispering tone",
    "sad": "Sad, somber, or downbeat tone",
    "enunciated": "Carefully enunciated or emphasized speech",
}

FILLER_LINES = [
    "Sure, let me check that for you.",
    "One second, looking that up now.",
    "Got it, give me just a moment.",
    "On it, checking right now.",
]


def _resample(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=-1 if x.shape[-1] <= x.shape[0] else 0)
    if orig_sr == target_sr or len(x) == 0:
        return np.ascontiguousarray(x, dtype=np.float32)
    g = gcd(target_sr, orig_sr)
    y = resample_poly(x, target_sr // g, orig_sr // g)
    return np.ascontiguousarray(y, dtype=np.float32)


def _decode_hf_audio(audio_col: dict[str, Any]) -> tuple[np.ndarray, int]:
    if audio_col.get("bytes"):
        wav, sr = sf.read(io.BytesIO(audio_col["bytes"]), dtype="float32")
        return wav, int(sr)
    if audio_col.get("array") is not None:
        return np.asarray(audio_col["array"], dtype=np.float32), int(audio_col["sampling_rate"])
    wav, sr = sf.read(audio_col["path"], dtype="float32")
    return wav, int(sr)


def _pad_to_frames(wav_24k: np.ndarray, max_seconds: float = 55.0) -> np.ndarray:
    max_samples = int(max_seconds * SAMPLE_RATE_HARU)
    x = wav_24k[:max_samples]
    n_frames = max(1, (len(x) + FRAME_SAMPLES - 1) // FRAME_SAMPLES)
    out = np.zeros(n_frames * FRAME_SAMPLES, dtype=np.float32)
    out[: len(x)] = x
    return out


@torch.no_grad()
def _encode_haru_latents(codec: Any, wav_24k: np.ndarray, device: torch.device) -> torch.Tensor:
    padded = _pad_to_frames(wav_24k)
    t = torch.from_numpy(padded).float().reshape(1, -1).to(device)
    enc = codec.encode(t)
    lat = codec.sample(enc) if hasattr(codec, "sample") else enc
    return lat[0].to(torch.float16).cpu()


def _encode_ids(tokenizer: Any, text: str) -> list[int]:
    out = tokenizer.encode(text, add_special_tokens=False)
    return list(out.ids) if hasattr(out, "ids") else list(out)


def _pack_chunk_tokens(tokenizer: Any, turns: list[tuple[int, str]], total_frames: int) -> torch.Tensor:
    """Haru native chunk alignment (matches `kaza/duplex_data.py:chunk_tokens`):
    `EOP` sits at `f - 1` right before the chunk's first token at frame `f`, chunk tokens follow
    one per frame with `PAD` elsewhere, never overwriting previous chunks or truncating mid-word.
    """
    toks = torch.full((total_frames,), PAD_ID, dtype=torch.int32)
    cursor = 0  # first free frame
    for start_f, text in sorted(turns, key=lambda x: x[0]):
        clean = re.sub(r"\s+", " ", str(text or "")).strip()
        if not clean:
            continue
        ids = _encode_ids(tokenizer, clean)
        if not ids:
            continue
        f = max(int(start_f), cursor + 1)  # EOP sits at f - 1, first text token at f
        if f + len(ids) > total_frames:
            break
        toks[f - 1] = EOP_ID
        toks[f : f + len(ids)] = torch.tensor(ids, dtype=torch.int32)
        cursor = f + len(ids)
    return toks


def _save_shard_and_manifest(
    records: list[dict[str, Any]],
    out_dir: Path,
    source: str,
    shard_idx: int,
) -> None:
    if not records:
        return
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    shard_name = f"{source}_{shard_idx:03d}.pt"
    torch.save(records, shards_dir / shard_name)
    manifest_path = out_dir / "manifest.jsonl"
    with open(manifest_path, "a", encoding="utf-8") as mf:
        for i, rec in enumerate(records):
            meta = {
                "id": rec["id"],
                "split": rec["split"],
                "source": rec["source"],
                "speaker_id": rec.get("speaker_id", ""),
                "shard": f"shards/{shard_name}",
                "idx": i,
                "num_frames": int(rec["user_latents"].shape[0]),
                "duration_s": round(int(rec["user_latents"].shape[0]) * FRAME_S, 2),
                "has_model_stream": rec.get("model_latents") is not None,
                "has_system_inject": any(s["type"] == "system_inject" for s in rec["segments"]),
                "eval_wav": rec.get("eval_wav"),
                "eval_label": rec.get("eval_label"),
            }
            mf.write(json.dumps(meta) + "\n")


def _make_card(haru_model: Any, topic: str, persona: str = "Warm, natural voice assistant") -> str:
    from haru.prompt import card_templates, render_card

    tmpl = card_templates()["templates"]["en"]
    return render_card(
        {"persona": persona, "name": "Sam", "backchannel": "mid", "other_name": "User", "situation": topic},
        tmpl,
    )


def _save_eval_wav(out_dir: Path, rec_id: str, wav_16k: np.ndarray) -> str:
    eval_dir = out_dir / "eval_raw"
    eval_dir.mkdir(parents=True, exist_ok=True)
    rel = f"eval_raw/{rec_id}.wav"
    sf.write(out_dir / rel, np.asarray(wav_16k, dtype=np.float32), SAMPLE_RATE_D1)
    return rel


def build_afrispeech_dialog(
    haru: Any,
    d1: Any,
    d1_proc: Any,
    out_dir: Path,
    device: torch.device,
    *,
    max_train_sec: float,
    max_val_sec: float,
    window_sec: float = 30.0,
) -> None:
    from huggingface_hub import hf_hub_download

    meta_p = hf_hub_download("intronhealth/afrispeech-dialog", "metadata.csv", repo_type="dataset")
    with open(meta_p, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # Deterministic conversation-disjoint split: last 7 files = val
    val_files = {r["file_name"] for r in rows[-7:]}
    card = _make_card(haru, "Natural pan-African English conversation.")

    train_s, val_s = 0.0, 0.0
    buf: list[dict[str, Any]] = []
    shard_i = 0

    for r in rows:
        fn = r["file_name"]
        split = "val" if fn in val_files else "train"
        if split == "train" and train_s >= max_train_sec:
            continue
        if split == "val" and val_s >= max_val_sec:
            continue

        rel_fn = fn if fn.startswith("data/") else f"data/{fn}"
        wav_path = hf_hub_download("intronhealth/afrispeech-dialog", rel_fn, repo_type="dataset")
        wav, sr = sf.read(wav_path, dtype="float32")
        wav_24k = _resample(wav, sr, SAMPLE_RATE_HARU)
        win_samples = int(window_sec * SAMPLE_RATE_HARU)
        step = win_samples
        for w_idx, start in enumerate(range(0, max(1, len(wav_24k) - int(5 * SAMPLE_RATE_HARU)), step)):
            if split == "train" and train_s >= max_train_sec:
                break
            if split == "val" and val_s >= max_val_sec:
                break
            chunk_24k = wav_24k[start : start + win_samples]
            if len(chunk_24k) < int(4.0 * SAMPLE_RATE_HARU):
                continue
            u_lat = _encode_haru_latents(haru.codec, chunk_24k, device)
            t_f = int(u_lat.shape[0])
            chunk_16k = _resample(chunk_24k, SAMPLE_RATE_HARU, SAMPLE_RATE_D1)
            d1_tgt = extract_d1_audio_targets(d1, d1_proc, chunk_16k, t_f, device)
            rec_id = f"afrispeech_{Path(fn).stem[:12]}_{w_idx:02d}"
            eval_wav = _save_eval_wav(out_dir, rec_id, chunk_16k) if split == "val" else None
            buf.append(
                {
                    "id": rec_id,
                    "split": split,
                    "source": "afrispeech_dialog",
                    "speaker_id": Path(fn).stem,
                    "system_prompt": card,
                    "segments": [{"type": "duplex", "start_f": 0, "end_f": t_f}],
                    "user_latents": u_lat,
                    "model_latents": None,
                    "model_tokens": None,
                    "ref_latents": None,
                    "d1_audio_targets": d1_tgt,
                    "transcript": (r.get("transcript") or "")[:600],
                    "eval_wav": eval_wav,
                    "eval_label": {
                        "domain": r.get("domain", "general"),
                        "country": r.get("country", ""),
                        "accent": r.get("accent", ""),
                    }
                    if split == "val"
                    else None,
                }
            )
            dur = t_f * FRAME_S
            if split == "train":
                train_s += dur
            else:
                val_s += dur
            if len(buf) >= 120:
                _save_shard_and_manifest(buf, out_dir, "afrispeech", shard_i)
                buf = []
                shard_i += 1

    _save_shard_and_manifest(buf, out_dir, "afrispeech", shard_i)
    print(f"[build] afrispeech_dialog: train={train_s/60:.1f}m val={val_s/60:.1f}m", flush=True)


def build_nigerian_english(
    haru: Any,
    d1: Any,
    d1_proc: Any,
    out_dir: Path,
    device: torch.device,
    *,
    max_train_sec: float,
    max_val_sec: float,
) -> None:
    from datasets import Audio, load_dataset

    card = _make_card(haru, "Nigerian-accented English voice assistant interaction.")
    buf: list[dict[str, Any]] = []
    shard_i = 0
    totals = {"train": 0.0, "val": 0.0}

    for hf_split, split, cap_s in (("train", "train", max_train_sec), ("validation", "val", max_val_sec)):
        ds = load_dataset(
            "benjaminogbonna/nigerian_accented_english_dataset", split=hf_split, streaming=True
        ).cast_column("audio", Audio(decode=False))
        for i, r in enumerate(ds):
            if totals[split] >= cap_s:
                break
            wav, sr = _decode_hf_audio(r["audio"])
            dur_raw = len(wav) / max(1, sr)
            if dur_raw < 1.0 or dur_raw > 45.0:
                continue
            wav_24k = _resample(wav, sr, SAMPLE_RATE_HARU)
            u_lat = _encode_haru_latents(haru.codec, wav_24k, device)
            t_f = int(u_lat.shape[0])
            wav_16k = _resample(wav, sr, SAMPLE_RATE_D1)
            d1_tgt = extract_d1_audio_targets(d1, d1_proc, wav_16k, t_f, device)
            rec_id = f"ng_en_{split}_{i:05d}"
            eval_wav = _save_eval_wav(out_dir, rec_id, wav_16k) if split == "val" else None
            buf.append(
                {
                    "id": rec_id,
                    "split": split,
                    "source": "nigerian_en",
                    "speaker_id": str(r.get("client_id", rec_id)),
                    "system_prompt": card,
                    "segments": [{"type": "duplex", "start_f": 0, "end_f": t_f}],
                    "user_latents": u_lat,
                    "model_latents": None,
                    "model_tokens": None,
                    "ref_latents": None,
                    "d1_audio_targets": d1_tgt,
                    "transcript": str(r.get("sentence", "")),
                    "eval_wav": eval_wav,
                    "eval_label": {"task": "nigerian_en_topic"} if split == "val" else None,
                }
            )
            totals[split] += t_f * FRAME_S
            if len(buf) >= 160:
                _save_shard_and_manifest(buf, out_dir, "nigerian_en", shard_i)
                buf = []
                shard_i += 1

    _save_shard_and_manifest(buf, out_dir, "nigerian_en", shard_i)
    print(f"[build] nigerian_en: train={totals['train']/60:.1f}m val={totals['val']/60:.1f}m", flush=True)


def build_ami_duplex(
    haru: Any,
    d1: Any,
    d1_proc: Any,
    out_dir: Path,
    device: torch.device,
    *,
    max_train_sec: float,
    max_val_sec: float,
    window_sec: float = 35.0,
) -> None:
    """Reconstruct true 2-channel human full-duplex windows from AMI `ihm` per-speaker headset mics."""
    from datasets import Audio, load_dataset

    card = _make_card(haru, "Natural multi-turn meeting conversation with overlaps and backchannels.")
    buf: list[dict[str, Any]] = []
    shard_i = 0
    totals = {"train": 0.0, "val": 0.0}

    for hf_split, split, cap_s in (("train", "train", max_train_sec), ("validation", "val", max_val_sec)):
        ds = load_dataset("edinburghcstr/ami", "ihm", split=hf_split, streaming=True).cast_column(
            "audio", Audio(decode=False)
        )
        # Group consecutive turns by meeting_id into windows of ~window_sec
        cur_meeting: str | None = None
        meeting_turns: list[dict[str, Any]] = []

        def _flush_meeting(mid: str, turns: list[dict[str, Any]]) -> None:
            nonlocal shard_i, buf
            if len(turns) < 4:
                return
            # Pick the 2 most active speakers in this window as user (A) and model (B)
            spk_counts: dict[str, int] = defaultdict(int)
            for t in turns:
                spk_counts[t["speaker_id"]] += 1
            if len(spk_counts) < 2:
                return
            top2 = sorted(spk_counts, key=spk_counts.__getitem__, reverse=True)[:2]
            spk_u, spk_m = top2[0], top2[1]
            t_start = min(t["begin_time"] for t in turns)
            t_end = min(t_start + window_sec, max(t["end_time"] for t in turns))
            dur = t_end - t_start
            if dur < 6.0:
                return
            n_frames = max(1, int(math.ceil(dur / FRAME_S)))
            n_samples = n_frames * FRAME_SAMPLES
            wav_u = np.zeros(n_samples, dtype=np.float32)
            wav_m = np.zeros(n_samples, dtype=np.float32)
            model_text_turns: list[tuple[int, str]] = []
            user_texts: list[str] = []
            ref_wav: np.ndarray | None = None

            for t in turns:
                if t["begin_time"] >= t_end:
                    continue
                w, sr = _decode_hf_audio(t["audio"])
                w24 = _resample(w, sr, SAMPLE_RATE_HARU)
                off = max(0, int((t["begin_time"] - t_start) * SAMPLE_RATE_HARU))
                end_s = min(n_samples, off + len(w24))
                if end_s <= off:
                    continue
                txt = str(t["text"]).lower().strip()
                if t["speaker_id"] == spk_u:
                    wav_u[off:end_s] += w24[: end_s - off]
                    user_texts.append(txt)
                elif t["speaker_id"] == spk_m:
                    wav_m[off:end_s] += w24[: end_s - off]
                    model_text_turns.append((off // FRAME_SAMPLES, txt))
                    if ref_wav is None and len(w24) >= int(1.5 * SAMPLE_RATE_HARU):
                        ref_wav = w24[: int(4.0 * SAMPLE_RATE_HARU)]

            if len(model_text_turns) < 2 or len(user_texts) < 2 or ref_wav is None:
                return
            wav_u = np.clip(wav_u, -0.99, 0.99)
            wav_m = np.clip(wav_m, -0.99, 0.99)

            u_lat = _encode_haru_latents(haru.codec, wav_u, device)
            m_lat = _encode_haru_latents(haru.codec, wav_m, device)
            r_lat = _encode_haru_latents(haru.codec, ref_wav, device)
            t_f = min(int(u_lat.shape[0]), int(m_lat.shape[0]))
            u_lat, m_lat = u_lat[:t_f], m_lat[:t_f]
            m_toks = _pack_chunk_tokens(haru.tokenizer, model_text_turns, t_f)
            if int((m_toks != PAD_ID).sum().item()) < 8:
                return
            u_16k = _resample(wav_u[: t_f * FRAME_SAMPLES], SAMPLE_RATE_HARU, SAMPLE_RATE_D1)
            d1_tgt = extract_d1_audio_targets(d1, d1_proc, u_16k, t_f, device)

            rec_id = f"ami_{split}_{mid}_{int(t_start):05d}"
            buf.append(
                {
                    "id": rec_id,
                    "split": split,
                    "source": "ami_duplex",
                    "speaker_id": f"{mid}_{spk_u}",
                    "system_prompt": card,
                    "segments": [{"type": "duplex", "start_f": 0, "end_f": t_f}],
                    "user_latents": u_lat,
                    "model_latents": m_lat,
                    "model_tokens": m_toks,
                    "ref_latents": r_lat,
                    "d1_audio_targets": d1_tgt,
                    "transcript": " ".join(user_texts)[:600],
                    "eval_wav": None,
                    "eval_label": None,
                }
            )
            totals[split] += t_f * FRAME_S
            if len(buf) >= 100:
                _save_shard_and_manifest(buf, out_dir, "ami_duplex", shard_i)
                buf = []
                shard_i += 1

        # Bucket AMI turns by (meeting_id, time_window_bucket) because parquet rows are not time-sorted
        buckets: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        for r in ds:
            if totals[split] >= cap_s:
                break
            mid = str(r["meeting_id"])
            win_k = int(float(r["begin_time"]) // window_sec)
            key = (mid, win_k)
            buckets[key].append(r)
            if len(buckets[key]) >= 16:
                turns_sorted = sorted(buckets.pop(key), key=lambda x: float(x["begin_time"]))
                _flush_meeting(mid, turns_sorted)
            if len(buckets) > 256:
                # Flush fullest bucket to keep RAM bounded
                best_k = max(buckets, key=lambda k: len(buckets[k]))
                turns_sorted = sorted(buckets.pop(best_k), key=lambda x: float(x["begin_time"]))
                _flush_meeting(best_k[0], turns_sorted)
        for (mid, _), turns in buckets.items():
            if totals[split] >= cap_s:
                break
            _flush_meeting(mid, sorted(turns, key=lambda x: float(x["begin_time"])))

    _save_shard_and_manifest(buf, out_dir, "ami_duplex", shard_i)
    print(f"[build] ami_duplex: train={totals['train']/60:.1f}m val={totals['val']/60:.1f}m", flush=True)


def build_expresso(
    haru: Any,
    d1: Any,
    d1_proc: Any,
    out_dir: Path,
    device: torch.device,
    *,
    max_train_sec: float,
    max_val_sec: float,
) -> None:
    from datasets import Audio, load_dataset

    card = _make_card(haru, "Expressive conversational English.")
    ds = load_dataset("ylacombe/expresso", "read", split="train", streaming=True).cast_column(
        "audio", Audio(decode=False)
    )
    buf: list[dict[str, Any]] = []
    shard_i = 0
    totals = {"train": 0.0, "val": 0.0}

    for i, r in enumerate(ds):
        if totals["train"] >= max_train_sec and totals["val"] >= max_val_sec:
            break
        spk = str(r.get("speaker_id", ""))
        style = str(r.get("style", "default")).lower()
        # Hold out ex04 speaker strictly for unseen-speaker val!
        split = "val" if spk == "ex04" else "train"
        if split == "train" and totals["train"] >= max_train_sec:
            continue
        if split == "val" and totals["val"] >= max_val_sec:
            continue
        if style not in EXPRESSO_EVAL_STYLES:
            continue

        wav, sr = _decode_hf_audio(r["audio"])
        wav_24k = _resample(wav, sr, SAMPLE_RATE_HARU)
        u_lat = _encode_haru_latents(haru.codec, wav_24k, device)
        t_f = int(u_lat.shape[0])
        wav_16k = _resample(wav, sr, SAMPLE_RATE_D1)
        d1_tgt = extract_d1_audio_targets(d1, d1_proc, wav_16k, t_f, device)
        rec_id = f"expresso_{split}_{i:05d}"
        eval_wav = _save_eval_wav(out_dir, rec_id, wav_16k) if split == "val" else None
        buf.append(
            {
                "id": rec_id,
                "split": split,
                "source": "expresso",
                "speaker_id": spk,
                "system_prompt": card,
                "segments": [{"type": "duplex", "start_f": 0, "end_f": t_f}],
                "user_latents": u_lat,
                "model_latents": None,
                "model_tokens": None,
                "ref_latents": None,
                "d1_audio_targets": d1_tgt,
                "transcript": str(r.get("text", "")),
                "eval_wav": eval_wav,
                "eval_label": {"task": "expresso_style", "style": style} if split == "val" else None,
            }
        )
        totals[split] += t_f * FRAME_S
        if len(buf) >= 160:
            _save_shard_and_manifest(buf, out_dir, "expresso", shard_i)
            buf = []
            shard_i += 1

    _save_shard_and_manifest(buf, out_dir, "expresso", shard_i)
    print(f"[build] expresso: train={totals['train']/60:.1f}m val={totals['val']/60:.1f}m", flush=True)


@torch.no_grad()
def build_lockstep_replay(
    haru: Any,
    d1: Any,
    d1_proc: Any,
    out_dir: Path,
    device: torch.device,
    *,
    num_train_calls: int,
    num_val_calls: int,
    call_seconds: float = 30.0,
) -> list[np.ndarray]:
    """Generate 2-channel frozen Haru-4B lockstep self-play replay & return reusable voice refs."""
    from haru import DuplexConfig, DuplexSession
    from haru.prompt import card_templates, render_card
    from kokoro import KPipeline

    tts = KPipeline(lang_code="a", device=str(device))
    ref_voices = ["af_heart", "am_michael", "bf_emma", "bm_george"]
    refs_24k: list[np.ndarray] = []
    for v in ref_voices:
        chunks = [a for _, _, a in tts("Hey there, it is really great to catch up with you today.", voice=v)]
        refs_24k.append(np.concatenate(chunks).astype(np.float32)[: int(4.0 * SAMPLE_RATE_HARU)])

    topics = [
        "Catch up about weekend plans and favorite local food.",
        "Discuss a busy workday and how to unwind in the evening.",
        "Plan a short road trip with friends and debate where to stop.",
        "Talk about a book, movie, or podcast you both enjoyed recently.",
    ]
    tmpl = card_templates()["templates"]["en"]
    n_frames = int(call_seconds * SAMPLE_RATE_HARU // FRAME_SAMPLES)
    buf: list[dict[str, Any]] = []
    shard_i = 0

    total_calls = num_train_calls + num_val_calls
    for cid in range(total_calls):
        split = "train" if cid < num_train_calls else "val"
        topic = topics[cid % len(topics)]
        ref_a, ref_b = refs_24k[cid % len(refs_24k)], refs_24k[(cid + 1) % len(refs_24k)]
        card_a = render_card({"persona": "Warm friend", "name": "Alex", "backchannel": "mid", "other_name": "Sam", "situation": topic}, tmpl)
        card_b = render_card({"persona": "Warm friend", "name": "Sam", "backchannel": "mid", "other_name": "Alex", "situation": topic}, tmpl)

        sa = DuplexSession(haru, card_a, ref_a, DuplexConfig(seed=2 * cid, speak_first=True, codec_backend="auto"))
        sb = DuplexSession(haru, card_b, ref_b, DuplexConfig(seed=2 * cid + 1, codec_backend="auto"))
        fa, fb = sa.start(), sb.start()
        wa, wb, tb = [fa.audio], [fb.audio], [fb.token]
        for _ in range(n_frames - 1):
            pa, pb = fa.audio, fb.audio
            fa, fb = sa.step(pb), sb.step(pa)
            wa.append(fa.audio)
            wb.append(fb.audio)
            tb.append(fb.token)
        wav_a = np.concatenate(wa).astype(np.float32)
        wav_b = np.concatenate(wb).astype(np.float32)
        tok_b = torch.as_tensor(tb, dtype=torch.int32)
        if int((tok_b != PAD_ID).sum().item()) < 5:
            continue

        u_lat = _encode_haru_latents(haru.codec, wav_a, device)
        m_lat = _encode_haru_latents(haru.codec, wav_b, device)
        r_lat = _encode_haru_latents(haru.codec, ref_b, device)
        t_f = min(int(u_lat.shape[0]), int(m_lat.shape[0]), int(tok_b.shape[0]))
        u_16k = _resample(wav_a[: t_f * FRAME_SAMPLES], SAMPLE_RATE_HARU, SAMPLE_RATE_D1)
        d1_tgt = extract_d1_audio_targets(d1, d1_proc, u_16k, t_f, device)

        buf.append(
            {
                "id": f"lockstep_{split}_{cid:04d}",
                "split": split,
                "source": "lockstep",
                "speaker_id": f"haru_ref_{cid % len(refs_24k)}",
                "system_prompt": card_b,
                "segments": [{"type": "duplex", "start_f": 0, "end_f": t_f}],
                "user_latents": u_lat[:t_f],
                "model_latents": m_lat[:t_f],
                "model_tokens": tok_b[:t_f],
                "ref_latents": r_lat,
                "d1_audio_targets": d1_tgt,
                "transcript": "",
                "eval_wav": None,
                "eval_label": None,
            }
        )
        if len(buf) >= 20:
            _save_shard_and_manifest(buf, out_dir, "lockstep", shard_i)
            buf = []
            shard_i += 1
        if (cid + 1) % 10 == 0 or cid == total_calls - 1:
            print(f"[build] lockstep progress: {cid + 1}/{total_calls} calls", flush=True)

    _save_shard_and_manifest(buf, out_dir, "lockstep", shard_i)
    print(f"[build] lockstep: train={num_train_calls} val={num_val_calls} calls ({call_seconds:.0f}s each)", flush=True)
    return refs_24k


def build_slurp_tool_injection(
    haru: Any,
    d1: Any,
    d1_proc: Any,
    out_dir: Path,
    device: torch.device,
    refs_24k: list[np.ndarray],
    *,
    max_train_clips: int,
    max_val_clips: int,
    seed: int = 42,
) -> None:
    """Real SLURP spoken tool commands + mid-call `<|im_start|>system` tool-result injection."""
    from datasets import Audio, load_dataset
    from kokoro import KPipeline

    tts = KPipeline(lang_code="a", device=str(device))
    rng = random.Random(seed)
    ds_client = None
    ds_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if ds_key:
        from openai import OpenAI

        ds_client = OpenAI(api_key=ds_key, base_url="https://api.deepseek.com")
        print("[build] Using DeepSeek (`deepseek-chat`) for context-matched tool_inject dialogues!", flush=True)
    else:
        print("[build] DEEPSEEK_API_KEY not set; using local sample_dynamic_tool_result() fallback.", flush=True)

    card = _make_card(haru, "Helpful voice assistant that communicates tool results naturally.")
    buf: list[dict[str, Any]] = []
    shard_i = 0

    def _synth_24k(text: str, voice: str) -> np.ndarray:
        chunks = [a for _, _, a in tts(text, voice=voice)]
        return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(FRAME_SAMPLES, dtype=np.float32)

    for hf_split, split, cap_n in (("train", "train", max_train_clips), ("devel", "val", max_val_clips)):
        ds = load_dataset("marcel-gohsen/slurp", split=hf_split, streaming=True).cast_column(
            "audio", Audio(decode=False)
        )
        seen_ids: set[int] = set()
        kept = 0
        for i, r in enumerate(ds):
            if kept >= cap_n:
                break
            rid = int(r["id"])
            if rid in seen_ids:
                continue
            seen_ids.add(rid)
            transcript = str(r.get("transcript") or "").strip()
            if len(transcript.split()) < 3:
                continue

            wav, sr = _decode_hf_audio(r["audio"])
            if len(wav) / max(1, sr) < 0.8:
                continue
            user_24k = _resample(wav, sr, SAMPLE_RATE_HARU)
            user_16k = _resample(wav, sr, SAMPLE_RATE_D1)

            intent = str(r.get("intent") or "general").lower()
            scenario = intent.split("_")[0]
            eval_scenario = scenario if scenario in SLURP_EVAL_SCENARIOS else "other"

            # Synthesize Haru filler + post-injection spoken answer on model channel
            m_voice = "af_heart" if (kept % 2 == 0) else "am_michael"
            triple = (
                generate_deepseek_tool_triple(ds_client, transcript, intent, is_issue=(rng.random() < 0.20))
                if ds_client is not None
                else None
            )
            if triple is not None:
                filler_txt, tool_note, answer_txt = triple
            else:
                filler_txt = rng.choice(FILLER_LINES)
                tool_note, answer_txt = sample_dynamic_tool_result(scenario, rng)

            filler_24k = _synth_24k(filler_txt, m_voice)
            answer_24k = _synth_24k(answer_txt, m_voice)
            pause_24k = np.zeros(int(0.35 * SAMPLE_RATE_HARU), dtype=np.float32)

            # Segment 1 (pre-injection): user speaks -> short pause -> Haru filler
            pre_u = np.concatenate([user_24k, np.zeros(len(pause_24k) + len(filler_24k), dtype=np.float32)])
            pre_m = np.concatenate([np.zeros(len(user_24k) + len(pause_24k), dtype=np.float32), filler_24k])
            # Segment 2 (post-injection): silence on user -> Haru speaks injected tool result
            post_u = np.zeros(len(answer_24k), dtype=np.float32)
            post_m = answer_24k

            u_pre_lat = _encode_haru_latents(haru.codec, pre_u, device)
            m_pre_lat = _encode_haru_latents(haru.codec, pre_m, device)
            t_pre = min(int(u_pre_lat.shape[0]), int(m_pre_lat.shape[0]))
            u_pre_lat, m_pre_lat = u_pre_lat[:t_pre], m_pre_lat[:t_pre]

            u_post_lat = _encode_haru_latents(haru.codec, post_u, device)
            m_post_lat = _encode_haru_latents(haru.codec, post_m, device)
            t_post = min(int(u_post_lat.shape[0]), int(m_post_lat.shape[0]))
            u_post_lat, m_post_lat = u_post_lat[:t_post], m_post_lat[:t_post]

            u_lat = torch.cat([u_pre_lat, u_post_lat], dim=0)
            m_lat = torch.cat([m_pre_lat, m_post_lat], dim=0)
            t_total = t_pre + t_post

            filler_start_f = min(t_pre - 1, (len(user_24k) + len(pause_24k)) // FRAME_SAMPLES)
            m_toks = _pack_chunk_tokens(haru.tokenizer, [(filler_start_f, filler_txt), (t_pre, answer_txt)], t_total)
            r_lat = _encode_haru_latents(haru.codec, refs_24k[kept % len(refs_24k)], device)

            # Align d1_audio_targets to the user utterance frames (first t_user frames), zero-pad rest
            t_user_f = max(1, min(t_pre, (len(user_24k) + FRAME_SAMPLES - 1) // FRAME_SAMPLES))
            d1_user = extract_d1_audio_targets(d1, d1_proc, user_16k, t_user_f, device)
            d1_tgt = torch.zeros((t_total, d1_user.shape[-1]), dtype=torch.bfloat16)
            d1_tgt[:t_user_f] = d1_user

            rec_id = f"slurp_tool_{split}_{kept:05d}"
            eval_wav = _save_eval_wav(out_dir, rec_id, user_16k) if split == "val" else None
            buf.append(
                {
                    "id": rec_id,
                    "split": split,
                    "source": "tool_inject",
                    "speaker_id": f"slurp_{rid}",
                    "system_prompt": card,
                    "segments": [
                        {"type": "duplex", "start_f": 0, "end_f": t_pre},
                        {"type": "system_inject", "text": f"Tool result ({tool_note})"},
                        {"type": "duplex", "start_f": t_pre, "end_f": t_total},
                    ],
                    "user_latents": u_lat,
                    "model_latents": m_lat,
                    "model_tokens": m_toks,
                    "ref_latents": r_lat,
                    "d1_audio_targets": d1_tgt,
                    "user_audio_frames": int(t_user_f),
                    "transcript": transcript,
                    "eval_wav": eval_wav,
                    "eval_label": {"task": "slurp_scenario", "scenario": eval_scenario, "intent": intent}
                    if split == "val"
                    else None,
                }
            )
            kept += 1
            if len(buf) >= 120:
                _save_shard_and_manifest(buf, out_dir, "tool_inject", shard_i)
                buf = []
                shard_i += 1

        print(f"[build] slurp_tool_inject ({split}): {kept} calls", flush=True)

    _save_shard_and_manifest(buf, out_dir, "tool_inject", shard_i)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Haru-D1 2-channel duplex + African EN + d1 targets")
    parser.add_argument("--out-dir", default="/vol/data")
    parser.add_argument("--scale", choices=["smoke", "full"], default="smoke")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Fresh manifest for clean builds
    manifest_path = out_dir / "manifest.jsonl"
    if manifest_path.exists():
        manifest_path.unlink()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from haru import HaruModel
    from transformers import AutoModel, AutoProcessor

    print(f"[build] Loading Haru-4B and {D1_OMNI_REPO} on {device}...", flush=True)
    haru = HaruModel.from_pretrained("higurashi-ai/Haru-4B", device=device)
    haru.eval()
    d1 = AutoModel.from_pretrained(D1_OMNI_REPO, trust_remote_code=True, dtype=torch.bfloat16).to(device).eval()
    d1_proc = AutoProcessor.from_pretrained(D1_OMNI_REPO, trust_remote_code=True)

    if args.scale == "smoke":
        refs = build_lockstep_replay(haru, d1, d1_proc, out_dir, device, num_train_calls=4, num_val_calls=2, call_seconds=15.0)
        build_afrispeech_dialog(haru, d1, d1_proc, out_dir, device, max_train_sec=180.0, max_val_sec=60.0, window_sec=20.0)
        build_nigerian_english(haru, d1, d1_proc, out_dir, device, max_train_sec=180.0, max_val_sec=60.0)
        build_ami_duplex(haru, d1, d1_proc, out_dir, device, max_train_sec=180.0, max_val_sec=60.0, window_sec=25.0)
        build_expresso(haru, d1, d1_proc, out_dir, device, max_train_sec=120.0, max_val_sec=60.0)
        build_slurp_tool_injection(haru, d1, d1_proc, out_dir, device, refs, max_train_clips=24, max_val_clips=16)
    else:
        # Full ~26 hrs train + ~2.4 hrs unseen-speaker val (fast on L4!)
        refs = build_lockstep_replay(haru, d1, d1_proc, out_dir, device, num_train_calls=120, num_val_calls=10, call_seconds=30.0)
        build_afrispeech_dialog(haru, d1, d1_proc, out_dir, device, max_train_sec=6.0 * 3600, max_val_sec=0.5 * 3600, window_sec=35.0)
        build_nigerian_english(haru, d1, d1_proc, out_dir, device, max_train_sec=4.0 * 3600, max_val_sec=0.5 * 3600)
        build_ami_duplex(haru, d1, d1_proc, out_dir, device, max_train_sec=8.0 * 3600, max_val_sec=0.5 * 3600, window_sec=40.0)
        build_expresso(haru, d1, d1_proc, out_dir, device, max_train_sec=2.0 * 3600, max_val_sec=0.3 * 3600)
        build_slurp_tool_injection(haru, d1, d1_proc, out_dir, device, refs, max_train_clips=1800, max_val_clips=250)

    print(f"[build] Done! Manifest written to {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
