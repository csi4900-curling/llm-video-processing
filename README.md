# Video processing pipeline — wheelchair curling throw detection

Scripts for preparing and labeling short clips:

1. **`preprocess_video.py`** — split a video into 5-second clips, and/or extract uniform-fps JPEG frames from those clips.
2. **`classify_curling.py`** — ask a local vision model (OpenAI-compatible endpoint, default `http://127.0.0.1:8888/v1`) whether each clip contains a wheelchair-curling throw; writes a per-run results JSON.
3. **`cosmos.py`** *(optional)* — the same labeling flow run directly on `nvidia/Cosmos3-Nano` via transformers, for models the unsloth endpoint cannot serve.
4. **`app/`** — PySide6 desktop GUI around the two scripts above (see [GUI](#4-gui)).

Source videos live in `media/`, and all pipeline output goes under `runs/<video stem>_<timestamp>/`. Both directories are git-ignored (their `.gitkeep` files keep them in the repo).

## Setup

**uv** (preferred — creates and manages `.venv/` automatically):

```sh
uv sync --all-extras   # everything: core + GUI + local Cosmos inference + dev tools
# or only what you need:
uv sync                # core scripts + GUI (requests, pydantic, PySide6)
uv sync --extra cosmos # + torch/transformers for cosmos.py
```

**pip** (alternative): `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`

Either way, **ffmpeg + ffprobe must be on PATH**; on Linux the GUI additionally needs GStreamer for video playback.

Put your inference server API key in `.env` (already created, git-ignored):

```
OPENAI_API_KEY=your-api-key-here
```

Key resolution priority: `--api-key` flag > `$OPENAI_API_KEY` env var > `.env`.

## 1. Preprocessing

### Split a video into 5-second clips

```sh
python preprocess_video.py /path/to/game.mp4
```

Creates a new unique run directory under `runs/` (override with `--output-dir`):

```
runs/game_20261007_150300/
├── clip_000/clip_000.mp4   # 5.0s
├── clip_001/clip_001.mp4   # 5.0s
└── clip_002/clip_002.mp4   # partial tail, kept if >= 1s
```

Cuts are frame-accurate (per-clip libx264 re-encode), audio is dropped. `--clip-length` changes the segment size. A final partial clip shorter than 1 s is a rounding artifact (e.g. one stray frame past the last full segment) and is dropped.

### Extract frames from clips

```sh
python preprocess_video.py runs/game_20261007_150300 --fps 4
```

Finds every clip under the directory and writes uniform 4-fps JPEGs next to each video: `frame_0001.jpg, frame_0002.jpg, ...` (one frame every 0.25 s). Re-running replaces that clip's frames (so a different `--fps` never leaves stale frames behind); frames are written to a temp dir first and moved into place on success, so one failing clip keeps its old frames and does not stop the rest — failures are listed at the end and the exit code is non-zero. `--jpeg-q` is ffmpeg's mjpeg scale, 2 (best) .. 31 (smallest), default 4.

## 2. Classification

Defaults: model = **currently loaded one on the server** (else `unsloth/Qwen3.8-27B-GGUF`), **frames mode @ 1 fps**, thinking `on`, concurrency 1, max_tokens uncapped, temperature omitted (server default).

```sh
# default run: JPEG frames at 1 fps (5 frames per a 5s clip), thinking on
python classify_curling.py runs/game_20261007_150300

# denser input, thinking off, explicit model and temperature
python classify_curling.py runs/game_20261007_150300 --fps 2 --thinking off --model unsloth/Qwen3.8-27B-GGUF --temperature 0.7

# send raw video instead of frames (auto-fallback to frames if the server rejects it)
python classify_curling.py runs/game_20261007_150300 --mode video

# single clip, dry run (shows discovered clips + resolved settings, sends nothing)
python classify_curling.py runs/game_20261007_150300/clip_007/clip_007.mp4 --dry-run
```

The `path` argument can be a single video file, a flat directory of clips, or a preprocessing run dir — it is searched recursively. Requests are independent and run with `--concurrency` (default 1 — safe for a self-hosted single-stream server) parallel workers.

### What the model sees (`--fps`)

In frames mode the model receives JPEGs at the target rate `--fps`:

- no `frame_*.jpg` in the clip folder yet → extracted from the clip video at `--fps` (e.g. `--fps 1` = one frame per second);
- frames already exist → **evenly subsampled** to `--fps` by counting and skipping, never "take the first N": with 20 pre-existing frames (5 s @ 4 fps) and `--fps 1`, frames 1, 5, 9, 13, 17 are sent; `--fps 2` would send 10.

So `--fps 1` → 5 frames per 5 s clip, `--fps 2` → 10, and so on.

### Thinking control

`--thinking on|off` (default `on`) maps to `chat_template_kwargs: {"enable_thinking": true|false}`.
Budget and effort specifics are intentionally **not** set per request — configure them at model load time on the server side, and switch runs with `--thinking off` for comparison.

- `--extra-body '{"top_p": 0.9}'` — raw JSON deep-merged into the request payload, last wins. Escape hatch for any other server-specific parameter.

The model's thinking text comes back in `message.reasoning_content` and is stored per clip as `thinking_text`.

### Other settings

- `--model` — by default the script queries `{endpoint}/models` and uses the currently loaded model if one is there, else `unsloth/Qwen3.8-27B-GGUF`; an explicit `--model` always wins. Also: `--endpoint`, `--api-key` (or `$OPENAI_API_KEY`, or `.env`)
- `--temperature` — optional; omitted by default so the loaded model's own default applies (note: temp 0 produced degenerate repeated outputs on this model)
- `--max-tokens` (default 0 = **uncapped**: the parameter is omitted from the request and the server decides; pass a value to cap generation)
- `--fps` / `--jpeg-q` — target frame rate for the model and quality of extracted frames (see "What the model sees")
- `--system-prompt` — a file path or literal prompt text (default `prompts/wheelchair_curling.md`; a minimalist variant is at `prompts/wheelchair_curling_minimal.md`, for models that do worse with the extended guidance)
- `--limit N`, `--timeout`, `--retries`, `--output FILE`

### Results JSON

One file per run, written next to the input: `results_<model>_<thinking>_<timestamp>.json`.

```jsonc
{
  "run": {          // full settings used: model, endpoint, mode, fps, temperature,
                    // max_tokens (null = uncapped), thinking level + exact chat_template_kwargs, ...
  },
  "results": [      // one entry per clip, in input order
    {
      "clip": ".../clip_003/clip_003.mp4",
      "is_curling_throw": true,
      "confidence": 0.95,
      "reason": "...",
      "description": "...",
      "thinking_text": "...",        // reasoning_content, null when thinking off
      "raw_answer": "...",           // verbatim model answer
      "input_mode_used": "video | frames (...) | frames (fallback: ...)",
      "n_input_items": 20,
      "latency_s": 12.3,
      "finish_reason": "stop",
      "tokens": {"prompt_tokens": ..., "completion_tokens": ..., "total_tokens": ...},
      "error": null                  // or a parse/validation error message
    }
  ]
}
```

Model answers are parsed tolerantly (code fences / surrounding prose) and then validated against the pydantic model `ClipJudgment` (`vp_common.py`), which mirrors the field rules in the system prompt: `is_curling_throw` bool, `confidence` in [0, 1] (a 0–100 answer is rescaled), `reason` and `description` required strings. Any formatting issue is flagged in that clip's `error` field (`validation error: ...`) while `raw_answer` keeps the verbatim text for inspection.

## 3. Local Cosmos3-Nano run (optional)

`cosmos.py` is a local-inference twin of `classify_curling.py`: same input handling (file / flat dir / run dir) and same results JSON — but it runs `nvidia/Cosmos3-Nano` directly via transformers (from the HF cache, `local_files_only`) because the unsloth endpoint cannot serve that model. Cosmos-specific defaults: **4 fps** sampling, greedy decoding unless a preset applies, 512 (no thinking) / 2048 (thinking) max tokens, and `--thinking on` by default (the `< think>` block instruction + thinking sampling preset; `--thinking off` restores the no-thinking greedy behaviour).

Output is **verdict-only**: as a pure image model it mostly repeats the same explanation and confidence, so those fields are not requested — the default prompt (`prompts/wheelchair_curling_cosmos.md`) asks for only `{"is_curling_throw": true|false}`, validated by `ClipJudgmentMinimal`. Per-clip records therefore have no `confidence`/`reason`/`description`.

```sh
python cosmos.py runs/game_20261007_150300                  # defaults: thinking on, 4 fps
python cosmos.py runs/game_20261007_150300 --thinking off   # no-thinking greedy behaviour
python cosmos.py runs/game_20261007_150300/clip_003/clip_003.mp4 --fps 2
python cosmos.py runs/game_20261007_150300 --dry-run        # clips + settings, without loading the model
```

`--system-prompt` accepts a file path or literal text. This script needs the `cosmos` extras (`uv sync --extra cosmos` — torch, transformers, ...). The model is loaded into GPU memory — check VRAM first. Clips are processed sequentially (single GPU); per-clip failures are recorded and the run continues, while an OOM aborts with peak-VRAM hints (`--limit` to shrink a run). `--dry-run` works even without torch installed.

## 4. GUI

A PySide6 desktop app around the two scripts above (it imports their functions — no logic is duplicated):

```sh
uv sync                           # core deps include PySide6 (see Setup)
python app/main.py                # or: python -m app.main
```

(On Linux, GStreamer is needed for video playback — see [Setup](#setup).)

**Choosing the GPU for video playback.** The FFmpeg multimedia backend may hardware-decode video on the GPU (NVDEC). If your inference server already fills GPU 0, decoding there can intermittently fail with `CUDA_ERROR_OUT_OF_MEMORY` while seeking/forwarding. Set `CUDA_VISIBLE_DEVICES` in `.env` to pin the app's decode to a spare GPU (value = physical index from `nvidia-smi`, e.g. `CUDA_VISIBLE_DEVICES=1`). It's applied at startup, before any CUDA context exists; a shell export of the same variable always wins. This only affects the app process — your inference server is separate and unaffected.

Three tabs:

- **Preprocess** — pick a video, set clip length / frame fps / JPEG quality, one click. Splits into clips and extracts frames in sequence (same ffmpeg commands as the CLI), and writes `run_info.json` into the run dir (source video + clip length) so the Watch tab can auto-resolve them.
- **Analyze & Label** — top: pick a run dir (clips are checkable, so you can classify a subset), endpoint/model (model list is fetched from `{endpoint}/models`), and all the `classify_curling.py` settings; bottom: a split-view browser — clip list on the left (model verdict + your label), video player / frame filmstrip / model reason on the right.
  - **Batches pause/resume across sessions.** Each batch is `<run dir>/gui_batches/<id>.json`, saved after every clip. Pause stops new requests (in-flight ones finish); you can even close the app mid-batch and resume later from the batch table — completed clips are skipped, errored ones retried. On completion the usual CLI-format `results_*.json` is written next to the run dir.
  - **Your labels** are personal reference only: every clip defaults to *no-throw*, press `T` (or the button) on a clip to mark it as a throw. Stored in `<run dir>/labels.json` (throws only). Keyboard: `T` toggle, `Space` play/pause, `↑/↓` navigate. Labels and overrides are keyed by clip, **per run dir, not per batch** — starting a new batch on the same clips keeps them, so you can compare recall/precision across settings or model runs against the same ground truth.
  - The toolbar shows **recall** (labeled throws the model also called yes / labeled throws that have a verdict so far) and **precision** (model-yes clips not overridden to no / all model-yes clips), updating live as you label and override. While a batch is still running, labeled throws not yet classified are shown as `N pending` rather than counted as misses, so a fresh run doesn't read as 0% recall.
- **Watch Throws** — review the *original* video with every model-detected throw marked on a timeline (timestamp = clip index × clip length). Jump to next/previous throw, scrub the timeline, change playback speed (1–8×). Throw jumps keep a playing video playing (and a paused one paused). Keyboard transport shortcuts while this tab is active: `←` / `→` seek ∓/± 5 s (one clip), `N` / `P` jump to next / previous throw — all are ignored while a text field or spin box has focus. The clips table shows each clip's model verdict and an **Override verdict** button: first click flips the model's answer, later clicks cycle back — overrides persist to `<run dir>/overrides.json` and update the timeline, the throw list, the precision metric and the Analyze tab's model column immediately. Only the model's verdict (± your overrides) defines a throw here; your labels feed the recall metric only.

Per-run-dir files created by the GUI: `run_info.json`, `labels.json`, `overrides.json`, `gui_batches/*.json`. The CLI scripts ignore all of them (they only look for videos and `frame_*.jpg`).

## Testing without a server

```sh
python tests/smoke_test.py
```

Generates a synthetic 12 s video, runs both scripts end-to-end against a local stub OpenAI-compatible server (which rejects video parts to exercise the frames fallback), and unit-checks the pydantic schema. It never contacts your real endpoint.
