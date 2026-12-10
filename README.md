# Haru-Jev / Haru-d1: Teaching Full-Duplex Voice AI When to Act

Integrating a non-generative decision model (**LiquidAI/d1-Omni-2B**, with its separate audio/vision encoders removed at runtime) directly with a full-duplex speech-to-speech backbone (**higurashi-ai/Haru-4B**) via a lightweight multi-layer feature bridge (`Eagle3LayerTap`).

Instead of retraining the speech backbone to emit function-call tokens or transcribing every spoken turn into text for a separate LLM, Haru-d1 taps directly into the internal full-attention representations that Haru-4B already builds while listening and projects them into the frozen `d1` decision backbone. Decisions run asynchronously alongside the live 7.5 Hz audio stream, allowing pause-free tool execution and calibrated abstention during hesitations or casual speech.

## Repository Structure

```text
haru_jev/
  __init__.py                  # Package exports
  bridge.py                    # Eagle3LayerTap multi-layer feature fusion bridge
  build_duplex_d1_data.py      # Offline duplex + d1 audio-target dataset builder
  d1_omni_eval.py              # Frozen d1-Omni-2B target extraction & bridge-vs-stock eval
  train_haru_d1_duplex.py      # Phase 1A (bridge warmup) + Phase 1B (joint LoRA + bridge) trainer
  modal_duplex_d1.py           # Modal L4 GPU runner (smoke, build, train)
  modal_haru_stage0.py         # Stage 0 Modal runner
  DarkOrbApp.tsx               # Interactive voice UI component
  tests/
    test_duplex_d1.py          # CPU unit tests for sequence assembly, bridge, and duplex losses
reports/
  bcur_abstract.md             # BCUR 2027 conference abstract
  d1_benchmark_results.json    # Decision backbone latency & accuracy benchmarks
  haru_d1_phase1_v2_metrics.json # Phase 1A/1B validation & unseen-speaker alignment metrics
```

## Quickstart & Reproducibility

### 1. Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Install Haru-4B
git clone --depth 1 https://github.com/higurashi-ai/Haru
pip install -e ./Haru/haru
```

### 2. Run Unit Tests (CPU)

```bash
pytest haru_jev/tests/test_duplex_d1.py -v
```

### 3. Build Dataset & Train (Modal L4 GPU)

```bash
# End-to-end smoke test (~0.5 hr audio: build + Phase 1A/1B + d1 eval)
modal run haru_jev/modal_duplex_d1.py --action smoke

# Full offline dataset build (writes to Modal Volume `haru-jev-data`)
modal run --detach haru_jev/modal_duplex_d1.py --action build --scale full

# Full Phase 1A + Phase 1B training (writes checkpoints to `haru-jev-checkpoints`)
modal run --detach haru_jev/modal_duplex_d1.py --action train --run-name haru_d1_phase1
```

### 4. Local Training (Single GPU)

```bash
python -m haru_jev.build_duplex_d1_data --out-dir ./data --scale smoke
python -m haru_jev.train_haru_d1_duplex --data-dir ./data --out-dir ./checkpoints/haru_d1_phase1
```

## License

Code in this repository is released for research transparency and reproducibility. Base models (`higurashi-ai/Haru-4B` under Apache-2.0 and `LiquidAI/d1-Omni-2B` under the LFM Open License v1.0) remain subject to their respective licenses.
