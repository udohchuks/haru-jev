"""Modal `L4` (24 GB) runner for Haru-4B (LoRA) + 8-Layer Eagle3LayerTap + LiquidAI/d1-Omni-2B.

Usage:
    # 1. Cheap end-to-end smoke test (~0.5 hr audio, verifies build + Phase 1A/1B + d1 eval on L4)
    modal run haru_jev/modal_duplex_d1.py --action smoke

    # 2. Full 30-hour offline build (resumable, writes to `haru-jev-data` Modal Volume)
    modal run --detach haru_jev/modal_duplex_d1.py --action build --scale full

    # 3. Full Phase 1A + 1B training on Modal L4 (writes checkpoints to `haru-jev-checkpoints`)
    modal run --detach haru_jev/modal_duplex_d1.py --action train --run-name haru_d1_phase1
"""

from __future__ import annotations

import sys

import modal

APP_NAME = "haru-d1-duplex"
DATA_MOUNT = "/vol/data"
CKPT_MOUNT = "/vol/checkpoints"
HF_CACHE_MOUNT = "/root/.cache/huggingface"

app = modal.App(APP_NAME)

data_vol = modal.Volume.from_name("haru-jev-data", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("haru-jev-checkpoints", create_if_missing=True)
hf_vol = modal.Volume.from_name("haru-jev-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libsndfile1", "espeak-ng")
    .pip_install(
        "torch",
        "torchvision",
        "torchaudio",
        "transformers==5.19.0",
        "peft>=0.14.0",
        "accelerate>=1.0.0",
        "datasets>=3.0.0",
        "huggingface_hub>=0.28.0",
        "numpy",
        "scipy",
        "soundfile",
        "pillow",
        "einops",
        "openai",
        "tensorboard",
        "kokoro>=0.9.4",
        "misaki[en]",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/higurashi-ai/Haru /opt/Haru",
        "pip install -e /opt/Haru/haru",
    )
    .env({"HF_HOME": HF_CACHE_MOUNT, "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("haru_jev")
)


@app.function(
    image=image,
    gpu="L4",
    timeout=60 * 60 * 6,
    secrets=[modal.Secret.from_name("deepseek-secret")],
    volumes={
        DATA_MOUNT: data_vol,
        HF_CACHE_MOUNT: hf_vol,
    },
)
def build_data_remote(scale: str = "smoke", subdir: str = "") -> None:
    from haru_jev.build_duplex_d1_data import main as build_main

    out_dir = f"{DATA_MOUNT}/{subdir}" if subdir else DATA_MOUNT
    sys.argv = ["haru_jev.build_duplex_d1_data", "--out-dir", out_dir, "--scale", scale]
    try:
        build_main()
    finally:
        data_vol.commit()
        hf_vol.commit()


@app.function(
    image=image,
    gpu="L4",
    timeout=60 * 60 * 12,
    volumes={
        DATA_MOUNT: data_vol,
        CKPT_MOUNT: ckpt_vol,
        HF_CACHE_MOUNT: hf_vol,
    },
)
def train_remote(
    run_name: str = "haru_d1_phase1",
    data_subdir: str = "",
    lora_r: int = 16,
    epochs_1a: int = 1,
    epochs_1b: int = 2,
    grad_accum: int = 4,
    lr_bridge_1a: float = 5e-4,
    lr_bridge_1b: float = 2e-4,
    lr_haru_1b: float = 5e-5,
    lambda_align: float = 200.0,
    lambda_fm: float = 1.0,
    max_d1_eval: int = 40,
) -> None:
    from haru_jev.train_haru_d1_duplex import main as train_main

    data_dir = f"{DATA_MOUNT}/{data_subdir}" if data_subdir else DATA_MOUNT
    out_dir = f"{CKPT_MOUNT}/{run_name}"
    sys.argv = [
        "haru_jev.train_haru_d1_duplex",
        "--data-dir",
        data_dir,
        "--out-dir",
        out_dir,
        "--lora-r",
        str(lora_r),
        "--epochs-1a",
        str(epochs_1a),
        "--epochs-1b",
        str(epochs_1b),
        "--grad-accum",
        str(grad_accum),
        "--lr-bridge-1a",
        str(lr_bridge_1a),
        "--lr-bridge-1b",
        str(lr_bridge_1b),
        "--lr-haru-1b",
        str(lr_haru_1b),
        "--lambda-align",
        str(lambda_align),
        "--lambda-fm",
        str(lambda_fm),
        "--max-d1-eval",
        str(max_d1_eval),
    ]
    try:
        train_main(on_commit=ckpt_vol.commit)
    finally:
        ckpt_vol.commit()
        hf_vol.commit()


@app.function(
    image=modal.Image.debian_slim(python_version="3.11").pip_install("tensorboard"),
    volumes={CKPT_MOUNT: ckpt_vol},
    min_containers=0,
    max_containers=1,
)
@modal.web_server(6006, startup_timeout=60)
def tensorboard_server() -> None:
    """Live TensorBoard UI reading `/vol/checkpoints` (`modal serve haru_jev/modal_duplex_d1.py`)."""
    import subprocess

    subprocess.Popen(
        [
            "tensorboard",
            "--logdir",
            CKPT_MOUNT,
            "--host",
            "0.0.0.0",
            "--port",
            "6006",
            "--reload_interval",
            "15",
        ]
    )


@app.function(
    image=image,
    volumes={DATA_MOUNT: data_vol},
    timeout=300,
)
def inspect_data_remote(subdir: str = "smoke", samples_per_source: int = 2) -> None:
    """Inspect 2 full verified samples per source + exact counts/durations from Modal Volume."""
    import json
    from collections import defaultdict
    from pathlib import Path
    import torch

    from haru_jev.build_duplex_d1_data import EOP_ID, PAD_ID

    root = Path(DATA_MOUNT) / subdir if subdir else Path(DATA_MOUNT)
    rows = [json.loads(l) for l in open(root / "manifest.jsonl", encoding="utf-8") if l.strip()]
    by_src: dict[str, list[dict]] = defaultdict(list)
    stats: dict[str, dict] = defaultdict(lambda: {"train_n": 0, "val_n": 0, "train_s": 0.0, "val_s": 0.0})
    for r in rows:
        src = r["source"]
        by_src[src].append(r)
        st = stats[src]
        if r["split"] == "train":
            st["train_n"] += 1
            st["train_s"] += float(r["duration_s"])
        else:
            st["val_n"] += 1
            st["val_s"] += float(r["duration_s"])

    print("=== VOLUME DATA SUMMARY ===", flush=True)
    for src, st in sorted(stats.items()):
        print(
            f"  {src:18s} | train={st['train_n']:4d} ({st['train_s']/60:5.1f}m) | "
            f"val={st['val_n']:4d} ({st['val_s']/60:4.1f}m)",
            flush=True,
        )

    for src, items in sorted(by_src.items()):
        print(f"\n================ SOURCE: {src} ================", flush=True)
        shard_cache: dict[str, list[dict]] = {}
        for m in items[:samples_per_source]:
            sh_path = m["shard"]
            if sh_path not in shard_cache:
                shard_cache[sh_path] = torch.load(root / sh_path, map_location="cpu", weights_only=False)
            rec = shard_cache[sh_path][int(m["idx"])]
            u_shape = tuple(rec["user_latents"].shape)
            m_shape = tuple(rec["model_latents"].shape) if rec.get("model_latents") is not None else None
            d1_shape = tuple(rec["d1_audio_targets"].shape)
            toks = rec.get("model_tokens")
            if toks is not None:
                n_eop = int((toks == EOP_ID).sum().item())
                n_pad = int((toks == PAD_ID).sum().item())
                n_txt = int(toks.numel() - n_eop - n_pad)
                tok_summary = f"len={toks.numel()} (EOP={n_eop}, text={n_txt}, PAD={n_pad})"
            else:
                tok_summary = "None (listening-only)"
            print(f"  [Sample] id={rec['id']} | split={rec['split']} | spk={rec.get('speaker_id')} | dur={m['duration_s']}s", flush=True)
            print(f"    shapes   : user={u_shape} model={m_shape} d1_targets={d1_shape}", flush=True)
            print(f"    tokens   : {tok_summary}", flush=True)
            print(f"    segments : {rec['segments']}", flush=True)
            print(f"    transcript: {repr(str(rec.get('transcript', ''))[:240])}", flush=True)
            if rec.get("eval_label"):
                print(f"    eval_label: {rec['eval_label']}", flush=True)


@app.local_entrypoint()
def main(
    action: str = "smoke",
    scale: str = "full",
    run_name: str = "haru_d1_phase1",
    lora_r: int = 16,
    epochs_1a: int = 1,
    epochs_1b: int = 2,
) -> None:
    if action == "smoke":
        build_data_remote.remote(scale="smoke", subdir="smoke")
        train_remote.remote(
            run_name="haru_d1_smoke",
            data_subdir="smoke",
            lora_r=lora_r,
            epochs_1a=1,
            epochs_1b=1,
            grad_accum=2,
            max_d1_eval=16,
        )
    elif action == "train_smoke":
        train_remote.remote(
            run_name="haru_d1_smoke",
            data_subdir="smoke",
            lora_r=lora_r,
            epochs_1a=1,
            epochs_1b=1,
            grad_accum=2,
            max_d1_eval=16,
        )
    elif action == "inspect":
        inspect_data_remote.remote(subdir="smoke", samples_per_source=2)
    elif action == "build":
        build_data_remote.remote(scale=scale, subdir="")
    elif action == "train":
        train_remote.remote(
            run_name=run_name,
            data_subdir="",
            lora_r=lora_r,
            epochs_1a=epochs_1a,
            epochs_1b=epochs_1b,
        )
    else:
        raise ValueError(f"Unknown --action {action!r}. Expected 'smoke', 'build', or 'train'.")
