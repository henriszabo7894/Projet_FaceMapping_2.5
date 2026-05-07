# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Artimir 2.0** — a real-time face mapping installation that animates painted portraits (La Joconde, Van Gogh self-portrait, Courbet's Le Désespéré) using a webcam feed and the LivePortrait deep learning model. Designed to run on a GPU workstation (RTX 5080) with commands arriving from a Raspberry Pi over HTTP.

## Setup

```bash
# Activate virtualenv
source .venv/bin/activate

# Install dependencies (torch/torchvision must be installed separately with CUDA support)
pip install -r requirements.txt

# Verify CUDA is working
python test_cuda.py

# Download LivePortrait weights (~500MB) from HuggingFace into ./weights/
python download_weights.py
```

The `weights/` directory is git-ignored. `download_weights.py` fetches from `KlingTeam/LivePortrait` on HuggingFace; `setup_models.py` is an older alternative using `KwaiVGI/LivePortrait`.

## Running

```bash
# Full server mode (production): starts FastAPI + webcam pipeline, listens on :8000
python mapping_server.py

# Simple real-time demo (no HTTP server, just local window)
python main.py
```

## Architecture

The system has three logical layers:

### 1. AI Engine (`ai_engine.py`) — `PortraitAnimator`
Loads 5 LivePortrait PyTorch models from `./weights/` into VRAM at startup:
- `appearance_feature_extractor` — extracts visual features from the source portrait (cached after first frame)
- `motion_extractor` — extracts 3D keypoints (pitch/yaw/roll + 21 keypoints) from both source and driving frames
- `warping_module` — warps source features using relative keypoint delta
- `spade_generator` (SPADEDecoder) — decodes warped features into an RGB image
- `stitching_retargeting_module` — contains 3 sub-networks (stitching, lip, eye retargeting)

**Key inference logic** (`generate_frame`): on first call, caches source features and initial driving keypoints. Each subsequent call computes a delta between the current and initial driving keypoints, then applies tunable weights (`MOTION=0.30`, `EXPRESSION=0.50`, `STABILIZER=0.85`) to drive the portrait. Source features are reused every frame for performance.

The model config lives at `liveportrait_src/src/config/models.yaml`.

### 2. Mapping Server (`mapping_server.py`) — main production entry point
Combines the AI engine with a FastAPI HTTP server running on port 8000. Manages three artworks (`joconde`, `vangogh`, `courbet`) and a shared `EngineState` protected by a threading lock.

**Narration system**: uses `pico2wave` (primary) or `espeak-ng` (fallback) to generate French audio for each artwork, played with `aplay`. Audio RMS levels are pre-computed per frame at 30fps to drive a mouth-animation overlay (`animate_narration_frame`).

**Engine states**: live (AI animation running), frozen (last frame held), narration (mouth-animated still + audio).

### 3. REST API endpoints

| Method | Path | Effect |
|--------|------|--------|
| GET | `/status` | Returns running/frozen/artwork/narration state |
| POST | `/command/start/{artwork_name}` | Switch active artwork (`joconde`\|`vangogh`\|`courbet`) |
| POST | `/command/freeze` | Hold on current frame |
| POST | `/command/resume` | Return to live animation |
| POST | `/command/capture` | Save current frame to `output/portrait.jpg` |
| GET | `/capture/file` | Download saved portrait JPEG |
| POST | `/command/stop` | Shut down server |
| POST | `/command/narration/start` | Generate + play narration for current artwork |
| POST | `/command/narration/pause` | SIGSTOP audio process |
| POST | `/command/narration/resume` | SIGCONT audio process |
| POST | `/command/narration/stop` | Kill narration, return to live |

### 4. LivePortrait source (`liveportrait_src/src/`)
Vendored copy of the LivePortrait model code. `ai_engine.py` injects this path into `sys.path` at import time. Do not modify files under `liveportrait_src/` — treat as a third-party dependency.

## Key constraints

- All source portrait images are cropped to 512×512 with a face-biased vertical crop (`start_y = (h - crop_size) * 0.2`) before being fed to the model.
- The AI engine resizes driving frames to 256×256 internally (`preprocess`) regardless of input size.
- `PortraitAnimator.reset_cache()` must be called when switching artworks to clear cached source features and initial keypoints.
- Thread safety: all reads/writes to `EngineState` fields must be done inside `with state.lock`.
- Output images go to `output/` (git-ignored). Audio files go to `audio/` (git-ignored).
