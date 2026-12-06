#!/usr/bin/env python3
"""Standalone stone-presence check with a local VLM (TODO.md P0, candidate B).

Asks Cosmos3-Nano whether any curling stone is visible in each clip, using
few frames (low --fps) to stay cheap. A clip with no visible stone cannot
contain a throw, so such clips could be skipped in LLM classification.

Experiment script only — not wired into the GUI or CLI pipeline; cosmos.py
remains the full throw-classification runner. Reuses cosmos.split_thinking
(importing cosmos loads no model).

LOADING THE MODEL USES SEVERAL GB OF VRAM — check GPU availability first;
--dry-run loads nothing. If the inference server occupies a GPU, export
CUDA_VISIBLE_DEVICES for this run (e.g. CUDA_VISIBLE_DEVICES=1).

Clip selection (--clips / --labeled-throws / --nonthrow-sample) works like
stone_filter.py: a validation set is all labeled throws plus a reproducible
random sample of non-labeled clips.

Examples:
  python stone_check_vlm.py runs/<run_dir> --dry-run
  python stone_check_vlm.py runs/<run_dir> --limit 5
  python stone_check_vlm.py runs/<run_dir> --clips clip_001,clip_032
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator


# experiments sit outside src/; make the pipeline modules importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cosmos import split_thinking

import vp_common as vpc
from stone_filter import read_labels, report_label_overlap, select_clips


# pyright: reportExplicitAny=false
# pyright: reportAny=false
# pyright: reportUnknownVariableType=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownArgumentType=false

MODEL_ID = "nvidia/Cosmos3-Nano"
# the VLM stone-check prompt variant lives with the experiments
DEFAULT_PROMPT_FILE = (
    Path(__file__).resolve().parent / "prompts" / "stone_visible_cosmos.md"
)
USER_PROMPT = (
    "Look at these frames and decide whether any curling stone is visible, "
    "exactly as defined in your instructions. Respond with ONLY the JSON "
    "object."
)
DEFAULT_FPS = 1.0  # few frames: a cheap presence check, not full labeling
MAX_NEW_TOKENS = 128  # verdict-only answer
OUTPUT_FILENAME = "stone_vlm.json"


class StoneVisibleJudgment(BaseModel):
    """Verdict-only schema for the stone-presence question."""

    model_config = ConfigDict(extra="ignore")

    stone_visible: bool

    @field_validator("stone_visible", mode="before")
    @classmethod
    def _coerce_bool(cls, v: object) -> object:
        return vpc.coerce_bool(v)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the VLM stone check."""
    parser = argparse.ArgumentParser(
        description=("VLM stone-presence check (TODO.md P0, candidate B)."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(__doc__ or "").split("Examples:", 1)[-1],
    )
    parser.add_argument(
        "path", help="clip file, flat dir of clips, or preprocessing run dir"
    )
    parser.add_argument(
        "--model",
        default=MODEL_ID,
        help=(
            f"Hugging Face model id from the local cache (default {MODEL_ID})"
        ),
    )
    parser.add_argument(
        "--system-prompt",
        default=str(DEFAULT_PROMPT_FILE),
        help=(
            "system prompt: a file path or literal prompt text "
            f"(default {DEFAULT_PROMPT_FILE})"
        ),
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=DEFAULT_FPS,
        help=(
            "frames per second sampled from each clip video "
            f"(default {DEFAULT_FPS:g}; lower is cheaper)"
        ),
    )
    parser.add_argument(
        "--clips",
        default=None,
        help="comma-separated clip keys to test (overrides other selection)",
    )
    parser.add_argument(
        "--labeled-throws",
        action="store_true",
        help="only test clips labeled as throws in labels.json",
    )
    parser.add_argument(
        "--nonthrow-sample",
        type=int,
        default=None,
        metavar="N",
        help="add a reproducible random sample of N non-labeled clips",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="only test the first N selected clips",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        metavar="FILE",
        help=f"results JSON path (default <path>/{OUTPUT_FILENAME})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="list clips and resolved settings; do not load the model",
    )
    return parser.parse_args()


def main() -> None:
    """Check each clip for visible stones with the local VLM."""
    args = parse_args()

    try:
        system_prompt = vpc.load_system_prompt(args.system_prompt)
    except OSError as e:
        sys.exit(f"error: cannot read system prompt file: {e}")

    base = Path(args.path).expanduser()
    clips = vpc.find_videos(base)
    if not clips:
        sys.exit(f"error: no video files found at {args.path}")
    labels = read_labels(base) if base.is_dir() else {}
    clips = select_clips(clips, args, labels)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "n_clips": len(clips),
                    "clips": [str(c) for c in clips],
                    "settings": {
                        "model": args.model,
                        "fps": args.fps,
                        "max_new_tokens": MAX_NEW_TOKENS,
                        "decoding": "greedy",
                        "system_prompt_file": str(args.system_prompt),
                    },
                },
                indent=2,
            )
        )
        return

    # torch/transformers are imported here (not at module level) so that
    # --dry-run works without them installed.
    try:
        import torch  # noqa: PLC0415
        from transformers import (  # noqa: PLC0415
            AutoProcessor,
            Cosmos3OmniForConditionalGeneration,
        )
    except ImportError as e:
        sys.exit(
            f"error: local inference requires torch and transformers ({e})"
        )

    print("loading model — this uses several GB of VRAM ...")
    try:
        processor = AutoProcessor.from_pretrained(
            args.model, local_files_only=True
        )
        model = Cosmos3OmniForConditionalGeneration.from_pretrained(
            args.model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            local_files_only=True,
        )
    except Exception as e:  # noqa: BLE001
        # Intentional catch-all: HF loader failures span many types.
        print("\nFAILED TO LOAD MODEL")
        print("=" * 70)
        print(e)
        print("=" * 70)
        sys.exit(1)

    model_device = next(model.parameters()).device
    results: list[dict] = []
    for done, clip in enumerate(clips, 1):
        t0 = time.monotonic()
        rec: dict = {
            "clip": str(clip),
            "stone_visible": None,
            "raw_answer": None,
            "latency_s": None,
            "error": None,
        }
        try:
            # Media before text, per NVIDIA's reasoner prompt guide.
            content = [
                {"type": "video", "path": str(clip.resolve())},
                {"type": "text", "text": USER_PROMPT},
            ]
            messages: list[dict[str, object]] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": content})

            try:
                inputs = processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                    processor_kwargs={
                        "fps": args.fps,
                        "cap_pixels_per_frame": True,
                    },
                )
            except Exception as e:  # noqa: BLE001
                # Intentional catch-all: the video/processor stack can fail
                # in many ways (decode errors, bad frames, ...).
                print("\nFAILED TO PROCESS VIDEO")
                print("=" * 70)
                print(e)
                print("=" * 70)
                sys.exit(1)

            for key, value in inputs.items():
                if isinstance(value, torch.Tensor):
                    inputs[key] = value.to(model_device)

            try:
                with torch.inference_mode():
                    # basedpyright cannot verify the Cosmos3 class conforms to
                    # the protocol used to type generate(); the call works at
                    # runtime.
                    gen = (
                        model.generate  # pyright: ignore[reportAttributeAccessIssue]
                    )
                    output_ids = gen(
                        **inputs,
                        do_sample=False,
                        max_new_tokens=MAX_NEW_TOKENS,
                    )
            except torch.cuda.OutOfMemoryError:
                print("\nCUDA OUT OF MEMORY")
                print("=" * 70)
                print(
                    "Peak VRAM:",
                    f"{torch.cuda.max_memory_allocated() / 1024**3:.2f} GB",
                )
                print("\nTry:")
                print("- fewer clips per run (--limit)")
                print(f"- lower FPS (currently {args.fps:g})")
                sys.exit(1)

            input_length = inputs["input_ids"].shape[1]
            generated_ids = output_ids[:, input_length:]
            response = processor.batch_decode(
                generated_ids, skip_special_tokens=True
            )[0]

            # Greedy verdict-only decoding: no < think> block is expected, but
            # split_thinking makes the answer robust if one slips in.
            _reasoning, final_answer = split_thinking(response)
            rec["raw_answer"] = final_answer or None

            parsed, err = vpc.parse_model_json(final_answer)
            if err:
                rec["error"] = f"parse error: {err}"
            else:
                try:
                    j = StoneVisibleJudgment.model_validate(parsed)
                except ValidationError as e:
                    rec["error"] = "validation error: " + "; ".join(
                        f"{'.'.join(str(x) for x in er['loc']) or '<root>'}: "
                        f"{er['msg']}"
                        for er in e.errors()
                    )
                else:
                    rec["stone_visible"] = j.stone_visible
        except Exception as e:  # noqa: BLE001
            # Intentional catch-all: the torch/transformers/av stack raises
            # many types (e.g. av.error.AVError on undecodable video); a
            # per-clip failure must be recorded, not crash the whole run.
            rec["error"] = str(e)
        rec["latency_s"] = round(time.monotonic() - t0, 2)

        results.append(rec)
        marks = {True: "STONE", False: "no stone", None: "?     "}
        mark = marks[rec["stone_visible"]]
        err = f"  ERROR: {rec['error']}" if rec["error"] else ""
        print(
            f"[{done}/{len(clips)}] {Path(rec['clip']).parent.name} -> "
            f"{mark} {rec['latency_s']}s{err}"
        )

    n_yes = sum(1 for r in results if r["stone_visible"] is True)
    n_no = sum(1 for r in results if r["stone_visible"] is False)
    n_err = sum(1 for r in results if r["error"])
    skip_rate = n_no / len(results) if results else 0.0
    print()
    print(f"stone visible: {n_yes}   no stone: {n_no}   errors: {n_err}")
    print(f"skip rate (no-stone clips): {100 * skip_rate:.1f}%")
    report_label_overlap(
        labels,
        {Path(r["clip"]).parent.name: r["stone_visible"] for r in results},
    )

    base_dir = base if base.is_dir() else base.parent
    doc = {
        "run": {
            "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "model": args.model,
            "fps": args.fps,
            "max_new_tokens": MAX_NEW_TOKENS,
            "system_prompt_file": str(args.system_prompt),
            "n_clips": len(results),
            "n_stone_visible": n_yes,
            "n_no_stone": n_no,
            "n_errors": n_err,
        },
        "results": results,
    }
    out_path = args.output or base_dir / OUTPUT_FILENAME
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"results -> {out_path}")


if __name__ == "__main__":
    main()
