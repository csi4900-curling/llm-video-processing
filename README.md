# Video processing pipeline — wheelchair curling throw detection

[![declauded](https://raw.githubusercontent.com/delip/declauded/main/declauded.svg)](https://github.com/delip/declauded) [![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)

Tools for building a wheelchair-curling throw dataset: cut broadcast footage
into short clips, detect the camera cuts and stone sightings that define each
clip, build contact sheets, then ask a vision model (a local
OpenAI-compatible server or Google Gemini) whether each clip shows a live
throw. A PySide6 GUI wraps the whole flow; every stage is also a standalone
script.

## Layout

```
src/           the pipeline: scripts, the GUI (src/app/) and prompts
experiments/   probes and beta tooling the pipeline does not use anymore
tests/         offline smoke tests (stub servers, no GPU, no network)
media/         source videos (git-ignored)
runs/          one directory per processed video (git-ignored)
```

`experiments/` holds threshold sweeps, ring/house color probes, VLM stone
checks and the beta release-probe tooling; see `experiments/PREFILTER_ANALYSIS.md`
for the no-stone-prefilter study. Nothing in `experiments/` is imported by the
supported pipeline. A few modules that look like probes (`stone_filter.py`,
`throw_windows.py`, `sheet_check.py`, `cut_stone_probe.py`) stay in `src/`
because the cut pipeline imports them.

## Setup

Uses [uv](https://docs.astral.sh/uv/) (manages `.venv/` itself):

```sh
uv sync                 # the whole default pipeline + GUI + GPU balancer
```

The default install covers preprocessing, the cut pipeline, contact sheets,
classification, the GUI and the GPU balancer. Add extras only for what you use:

```sh
uv sync --extra cosmos  # local Cosmos3-Nano inference (experiments/cosmos.py)
uv sync --extra dev     # ruff + basedpyright
uv sync --extra notes   # slide tooling under notes/presentation (python-pptx)
```

If a venv already exists and you want to add an extra, pass every extra you
want (or `uv sync --all-extras`): a subset `uv sync --extra X` prunes the
other extras out of the shared venv. ffmpeg and ffprobe must be on PATH; on
Linux the GUI additionally needs GStreamer for video playback.

Copy `.env.example` to `.env` and fill in what you use: `OPENAI_API_KEY` for
the local server, `GEMINI_API_KEY` for Gemini, `GEMINI_PAID=1` if you are on a
paid Gemini plan (lifts the free-tier client rate cap so concurrency
parallelizes), `CUDA_VISIBLE_DEVICES` to pin the GUI's video decode to a spare
GPU. Key priority: `--api-key` flag, then env var, then `.env`.

## GUI

```sh
uv run --no-sync python src/app/main.py
```

Three tabs. Preprocess runs the full cut pipeline in one click (stone
detection, camera cuts, cut scoring, clip set, contact sheets, preview clips).
Analyze & Label classifies clips in resumable batches (pause/resume across
sessions, per-batch overrides, precision/recall against your own labels).
Watch Throws plays the source video with the model's throws on a timeline.

## CLI pipeline

Source videos live in `media/`; every run gets its own
`runs/<video stem>_<timestamp>/` directory.

1. Split and extract frames:

   ```sh
   uv run --no-sync python src/preprocess_video.py media/game.mp4 --fps 1
   ```

2. Cut pipeline (the GUI runs these same stages in-process):

   ```sh
   uv run --no-sync python src/stone_motion.py runs/<run> --save-boxes
   uv run --no-sync python src/cut_stone_probe.py runs/<run>
   uv run --no-sync python src/cut_conf_test.py runs/<run>
   uv run --no-sync python src/cut_clips.py runs/<run>
   ```

   `stone_motion` scores stone sightings (YOLO), `cut_stone_probe` detects
   camera cuts, `cut_conf_test` scores the candidate cut frames, `cut_clips`
   applies the two-tier stone-confidence gate and writes
   `runs/<run>/cut_clips_final/` plus its manifest. `src/condensed.py` builds
   an alternative anchor-based clip set.

3. Contact sheets (one image per clip, detector box on frame 10):

   ```sh
   uv run --no-sync python src/clip_sheet.py --all runs/<run>/cut_clips_final
   ```

4. Classify:

   ```sh
   uv run --no-sync python src/classify_curling.py runs/<run>/cut_clips_final
   uv run --no-sync python src/classify_curling.py runs/<run> --backend gemini
   ```

   Default input mode is one contact sheet per clip (`--mode sheet`); frames
   and raw video are also available. The OpenAI backend talks to a local
   server (default `http://127.0.0.1:8888/v1`); the Gemini backend enforces a
   5 requests/minute client-side cap on the free tier unless `GEMINI_PAID` is
   set. Results are a per-run JSON in CLI format that the GUI also reads.

5. Preview clips as videos (GUI-only stage, but runnable):

   ```sh
   uv run --no-sync python src/preview_clips.py runs/<run>/cut_clips_final
   ```

## Multi-GPU classification (gpu_lb)

Classification is the slow part of a full match. `src/gpu_lb.py` runs N
replicas of one GGUF model, one per GPU, behind a single load-balanced
OpenAI-compatible endpoint, so client concurrency spreads across cards
instead of queueing behind one server.

```sh
uv run --no-sync python src/gpu_lb.py         # 2 replicas, GPUs 0+1, :8000
uv run --no-sync python src/gpu_lb.py --check # prerequisites only
uv run --no-sync python src/gpu_lb.py --fake  # stub replicas, no GPU needed
```

Each replica is an `unsloth run --api-only` llama.cpp server pinned to one
card, keeping the GGUF quantized (the Unsloth Python loader would
dequantize it to bf16 and not fit a 24 GB card). With no `--model`, a
picker lists the GGUF repos already in your HuggingFace cache, re-scans on
request and accepts any repo id, like the GUI's model combo; `--model`
takes any HF repo or local path. The quant is not hard-coded either: a
blank `--variant` serves the quant already downloaded for that repo.
Point any OpenAI client at
`http://127.0.0.1:8000/v1`: the GUI's Analyze tab endpoint field, or
`classify_curling.py --endpoint`. Routing is least-loaded by default
(`--routing`), each replica gets a 32768-token context (`--max-seq-length`,
0 = model default), two decode slots (`--parallel 2`) and the vision
projector on the GPU (`--mmproj-offload`; `--no-mmproj-offload` to let
Unsloth decide), `--speculative-type dflash` to force the draft model on
both cards (auto may drop it on tighter ones), and replicas start at
port 8890 (`--base-port`; 8888 is unsloth-desktop's). A status page with per-replica in-flight and served
counts lives at `http://127.0.0.1:8000/`, and Ctrl-C tears every replica
down. The Analyze tab also has a Start balancer button: a dialog (model
from your HuggingFace cache, GPUs, context, port) spawns `gpu_lb.py`,
mirrors its log into the tab, points the endpoint field at it, and
stopping the GUI stops the balancer and its replicas. `--attach URL[=KEY]`
balances servers you started yourself; `--gpus 0,1` and `--pin {env,gpu-flag}`
choose placement. Replica logs land in `gpu_lb_logs/` (git-ignored).

## Prompts

`src/prompts/scenedetect_throws.md` is the only prompt the pipeline ships
with and the one validated against the cut clips; the older variants (cosmos,
strict, minimal, standard) live in `experiments/prompts/`. Override with
`--system-prompt <file or text>`.

## Tests and checks

```sh
uv run --no-sync python tests/smoke_test.py       # offline CLI pipeline test
uv run --no-sync python tests/gui_smoke_test.py   # offscreen Qt GUI test
uv run --no-sync ruff check .
uv run --no-sync basedpyright
```

Both smoke tests run against stub HTTP servers and synthetic videos, so they
need no GPU and no real endpoint. The lint and type-check gates are the repo's
quality bar: ruff with `select = ["ALL"]` and basedpyright in standard mode
must stay at zero errors and zero warnings.

## License

Distributed under the MITNC-1.0 License. See [LICENSE](LICENSE) for more
information.
