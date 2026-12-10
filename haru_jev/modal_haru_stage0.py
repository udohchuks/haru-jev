"""Stage 0 — Official `higurashi-ai/Haru` Server + `flash-linear-attention` + Merged Phase 1B LoRA on Modal `L4`.

Uses Haru's unmodified official `haru.server.serve()` (`DemoServer`, official React UI,
official `/api/session` + `/api/chat` WebSocket transport with `--webrtc auto`).
The ONLY changes from stock Haru are:
1. `flash-linear-attention` installed in the container image.
2. `HaruLoRABackend(LocalBackend)` loading and merging `haru_lora.pt` in-place.

Deploy:
    modal deploy haru_jev/modal_haru_stage0.py
"""

from __future__ import annotations

import logging
import subprocess
import sys
import time
from pathlib import Path

import modal

APP_NAME = "haru-d1-live-demo"
CKPT_MOUNT = "/vol/checkpoints"
HF_CACHE_MOUNT = "/root/.cache/huggingface"

app = modal.App(APP_NAME)

ckpt_vol = modal.Volume.from_name("haru-jev-checkpoints", create_if_missing=True)
hf_vol = modal.Volume.from_name("haru-jev-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libsndfile1", "nodejs", "npm")
    .run_commands(
        "git clone --depth 1 https://github.com/higurashi-ai/Haru /opt/Haru",
        'pip install -e "/opt/Haru/haru[webrtc]" "peft>=0.14.0" "transformers==5.19.0"',
        "cd /opt/Haru/client && npm ci",
    )
    .pip_install("flash-linear-attention", "edge-tts")
    .run_commands(
        "mkdir -p /opt/Haru/haru/haru/assets/voices",
        'edge-tts --voice en-US-AriaNeural --text "Hi there, I am Haru. It is really nice to meet you today. What would you like to talk about?" --write-media /tmp/en_ref.mp3',
        "ffmpeg -y -i /tmp/en_ref.mp3 -ar 24000 -ac 1 /opt/Haru/haru/haru/assets/voices/en.flac && rm -f /tmp/en_ref.mp3",
    )
    .add_local_file("haru_jev/DarkOrbApp.tsx", "/opt/Haru/client/src/DarkOrbApp.tsx", copy=True)
    .run_commands(
        """python3 -c 'from pathlib import Path; Path("/opt/Haru/client/src/app.tsx").write_text("import ReactDOM from \\"react-dom/client\\";\\nimport \\"./index.css\\";\\nimport { DarkOrbApp } from \\"./DarkOrbApp\\";\\nReactDOM.createRoot(document.getElementById(\\"root\\") as HTMLElement).render(<DarkOrbApp />);\\n")'""",
        "cd /opt/Haru/client && npm run build",
    )
    .env({"HF_HOME": HF_CACHE_MOUNT, "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("haru_jev")
)


def run_stage0_server(
    ckpt_dir: str = f"{CKPT_MOUNT}/haru_d1_phase1_v2",
    host: str = "0.0.0.0",
    port: int = 8000,
) -> None:
    """Run Haru's official `serve()` with `HaruLoRABackend` (merged Phase 1B LoRA)."""
    import aiohttp.web
    import torch
    from haru.backends import LocalBackend
    from haru.models import load_model
    from haru.server import build_parser, serve
    from peft import LoraConfig, inject_adapter_in_model

    # Modal's reverse proxy strips Sec-WebSocket-Extensions from 101 responses and drops
    # permessage-deflate frames; default aiohttp WebSocketResponse to compress=False.
    _orig_ws_response = aiohttp.web.WebSocketResponse

    class _NoCompressWebSocketResponse(_orig_ws_response):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("compress", False)
            super().__init__(*args, **kwargs)

    aiohttp.web.WebSocketResponse = _NoCompressWebSocketResponse

    logger = logging.getLogger("haru.stage0")

    class HaruLoRABackend(LocalBackend):
        def __init__(self, lora_ckpt_dir: Path, **kwargs):
            super().__init__(**kwargs)
            self.lora_ckpt_dir = lora_ckpt_dir

        def _load(self) -> None:
            t0 = time.perf_counter()
            self.model = load_model(self.model_path, device=self.device)
            lm_cfg = LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.0,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
            proj_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=["fc1", "fc2"])
            inject_adapter_in_model(lm_cfg, self.model.lm)
            inject_adapter_in_model(proj_cfg, self.model.user_audio_proj)
            inject_adapter_in_model(proj_cfg, self.model.model_audio_proj)

            lora_path = self.lora_ckpt_dir / "haru_lora.pt"
            lora_sd = torch.load(lora_path, map_location="cpu", weights_only=True)
            missing, unexpected = self.model.load_state_dict(lora_sd, strict=False)
            missing_lora = [k for k in missing if "lora_" in k]
            assert not unexpected, f"Unexpected LoRA keys: {unexpected[:5]}"
            assert not missing_lora, f"Missing LoRA keys: {missing_lora[:5]}"

            merged_count = 0
            for root in (self.model.lm, self.model.user_audio_proj, self.model.model_audio_proj):
                for m in root.modules():
                    if hasattr(m, "merge") and callable(m.merge):
                        m.merge()
                        merged_count += 1
            self.model.eval()
            logger.info(
                "Loaded & merged %d LoRA modules (%s) in %.1fs",
                merged_count,
                lora_path,
                time.perf_counter() - t0,
            )
            if self.warmup_frames > 0:
                self._warm_up()

    parser = build_parser()
    args = parser.parse_args(
        [
            "--host",
            host,
            "--port",
            str(port),
            "--static",
            "/opt/Haru/client/dist",
            "--device",
            "cuda",
            "--language",
            "en",
            "--codec-backend",
            "torch",
            "--webrtc",
            "auto",
        ]
    )
    backend = HaruLoRABackend(
        Path(ckpt_dir),
        model=args.model or args.hf_repo or "higurashi-ai/Haru-4B",
        device=args.device,
        warmup_frames=args.warmup_frames,
        codec_backend=args.codec_backend,
        codec_num_stages=args.codec_num_stages,
    )
    serve(parser, args, backend)


@app.function(
    image=image,
    gpu="L4",
    min_containers=0,
    scaledown_window=300,
    volumes={
        CKPT_MOUNT: ckpt_vol,
        HF_CACHE_MOUNT: hf_vol,
    },
)
@modal.concurrent(max_inputs=8)
@modal.web_server(port=8000, startup_timeout=180)
def haru_stage0_web():
    subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from haru_jev.modal_haru_stage0 import run_stage0_server; run_stage0_server()",
        ]
    )
