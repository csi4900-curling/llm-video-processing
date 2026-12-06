#!/usr/bin/env python3
"""Label clips as wheelchair-curling throws using NVIDIA Cosmos3-Nano locally.

Local-inference twin of classify_curling.py: same input handling (a clip
file, a flat directory of clips, or a preprocessing run dir — searched
recursively) and the same per-run results JSON. The only difference is that
it runs the model directly via transformers instead of querying an
OpenAI-compatible endpoint, because the unsloth server cannot serve this
model.

Cosmos-specific defaults: 4 fps sampling, greedy decoding unless thinking/
sampling presets apply, and 512 (no thinking) / 2048 (thinking) max tokens.
Thinking is ON by default to match the classify flow; --thinking off
restores the no-thinking greedy behaviour.

Output is verdict-only: this is a pure image model that mostly repeats the
same explanation and confidence, so those fields are not requested — the
default prompt (prompts/wheelchair_curling_cosmos.md) asks for only
{"is_curling_throw": true|false}, validated by ClipJudgmentMinimal.

This loads a large model into GPU memory — check VRAM before running.
--dry-run shows the discovered clips and resolved settings WITHOUT loading
the model, so it works even when torch/transformers are not installed.

Examples:
  python cosmos.py runs/game_20261007_150300    # thinking on, 4 fps (default)
  python cosmos.py runs/game_20261007_150300 --thinking off
  python cosmos.py runs/game_20261007_150300/clip_003/clip_003.mp4 --fps 2
  python cosmos.py runs/game_20261007_150300 --dry-run
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError


# experiments sit outside src/; make the pipeline modules importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vp_common import (
    ClipJudgmentMinimal,
    find_videos,
    load_system_prompt,
    parse_model_json,
)


# pyright: reportExplicitAny=false
# pyright: reportAny=false
# pyright: reportImplicitStringConcatenation=false
# pyright: reportUnknownVariableType=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownArgumentType=false


# ============================================================
# Configuration
# ============================================================

MODEL_ID = "nvidia/Cosmos3-Nano"
# the Cosmos prompt variants live with the experiments that use them
DEFAULT_PROMPT_FILE = (
    Path(__file__).resolve().parent
    / "prompts"
    / "wheelchair_curling_cosmos.md"
)

# Same short task prompt as classify_curling.py — the system prompt file
# carries all the labeling rules (and, for this model, only the verdict).
USER_PROMPT = (
    "Analyze this short clip and decide whether it contains a wheelchair-"
    "curling throw, exactly as defined in your instructions. Respond with "
    "ONLY the JSON object."
)

DEFAULT_FPS = 4.0
# Original defaults, kept identical so runs behave like the first version did
# (greedy decoding, 512 new tokens). Thinking mode gets a larger budget because
# it must emit reasoning plus the answer.
DEFAULT_MAX_NEW_TOKENS = 512
THINK_MAX_NEW_TOKENS = 2048

# Appended to the user prompt when --thinking on. From NVIDIA's reasoner prompt
# guide ("Turn Reasoning On Or Off"). Makes the model reason before answering.
THINK_INSTRUCTION = """\

Answer the question using the following format:

< think>
Your reasoning.
< /think>

Write your final answer immediately after the < /think> tag.
"""

# Sampling presets from NVIDIA's reasoner prompt guide ("Sampling Parameters").
# Note: the guide also lists presence_penalty, but this model's transformers
# generate() rejects it as an unused kwarg, so it is intentionally omitted.
SAMPLING_NO_THINK: dict[str, object] = {
    "do_sample": True,
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "repetition_penalty": 1.0,
}
SAMPLING_THINK: dict[str, object] = {
    "do_sample": True,
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "repetition_penalty": 1.0,
}


# ============================================================
# Output parsing helpers
# ============================================================


def split_thinking(text: str) -> tuple[str | None, str]:
    """Split model output into (reasoning, final_answer).

    Returns reasoning=None when no < think> block is present. Tolerates the
    spaced "< think>" variant some prompts produce, and an unclosed tag at the
    end (i.e. generation was truncated inside the thinking block).
    """
    closed = re.search(
        r"<\s*think\s*>(.*?)<\s*/\s*think\s*>",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if closed:
        return closed.group(1).strip(), text[closed.end() :].strip()

    open_tag = re.search(
        r"<\s*think\s*>(.*)$", text, flags=re.DOTALL | re.IGNORECASE
    )
    if open_tag:
        return open_tag.group(1).strip(), ""

    return None, text.strip()


# ============================================================
# CLI
# ============================================================


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the Cosmos3-Nano runner."""
    parser = argparse.ArgumentParser(
        description=(
            "Label clips as wheelchair-curling throws using Cosmos3-Nano "
            "locally."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(__doc__ or "").split("Examples:", 1)[-1],
    )
    parser.add_argument(
        "path",
        help="clip file, flat dir of clips, or preprocessing run dir "
        "(searched recursively)",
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
            "Frames per second sampled from each clip video "
            f"(default: {DEFAULT_FPS:g}). Lower this if you run out of VRAM."
        ),
    )
    parser.add_argument(
        "--thinking",
        choices=["on", "off"],
        default="on",
        help=(
            "Thinking on/off (default on): on appends the < think> "
            "instruction and uses the thinking sampling preset; off keeps "
            "the plain prompt and greedy decoding unless --sample is given"
        ),
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help=(
            "Maximum number of tokens to generate. Defaults to "
            f"{DEFAULT_MAX_NEW_TOKENS} (no thinking) or "
            f"{THINK_MAX_NEW_TOKENS} with --thinking on."
        ),
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help=(
            "Use NVIDIA's recommended sampling (temperature/top_p) for a "
            "no-thinking run instead of the default greedy decoding. Greedy "
            "is more deterministic and usually more reliable for yes/no "
            "questions."
        ),
    )
    parser.add_argument(
        "--greedy",
        action="store_true",
        help=(
            "Force deterministic greedy decoding (do_sample=False). "
            "Overrides the thinking/sampling presets; the < think> "
            "instruction is still appended when --thinking on."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="only process the first N clips",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        metavar="FILE",
        help=(
            "results JSON path (default: "
            "results_<model>_<thinking>_<timestamp>.json next to the input)"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="show discovered clips and resolved settings; do not load "
        "the model",
    )
    return parser.parse_args()


def build_user_prompt(args: argparse.Namespace) -> str:
    """Assemble the user prompt, appending the thinking-mode instruction."""
    prompt = USER_PROMPT
    if args.thinking == "on":
        prompt += THINK_INSTRUCTION
    return prompt


def resolve_generation(
    args: argparse.Namespace,
) -> tuple[int, dict[str, object]]:
    """Return (max_tokens, gen_kwargs) for model.generate from the flags.

    Greedy decoding is the default; sampling applies automatically with
    --thinking on, or via --sample for no-thinking runs; --greedy overrides.
    """
    max_tokens = (
        args.max_new_tokens
        if args.max_new_tokens is not None
        else THINK_MAX_NEW_TOKENS
        if args.thinking == "on"
        else DEFAULT_MAX_NEW_TOKENS
    )
    gen_kwargs: dict[str, object] = {"max_new_tokens": max_tokens}
    if args.greedy:
        gen_kwargs["do_sample"] = False
    elif args.thinking == "on":
        gen_kwargs.update(SAMPLING_THINK)
    elif args.sample:
        gen_kwargs.update(SAMPLING_NO_THINK)
    else:
        gen_kwargs["do_sample"] = False
    return max_tokens, gen_kwargs


# ============================================================
# Main
# ============================================================


def main() -> None:
    """Discover clips, load Cosmos3-Nano once, and label each clip in turn."""
    args = parse_args()

    try:
        system_prompt = load_system_prompt(args.system_prompt)
    except OSError as e:
        sys.exit(
            f"error: cannot read system prompt file {args.system_prompt}: {e}"
        )

    clips = find_videos(Path(args.path))
    if not clips:
        sys.exit(f"error: no video files found at {args.path}")
    if args.limit:
        clips = clips[: args.limit]

    max_tokens, gen_kwargs = resolve_generation(args)

    if args.dry_run:
        dry = {
            "n_clips": len(clips),
            "clips": [str(c) for c in clips],
            "settings": {
                "model": args.model,
                "mode": "local",
                "fps": args.fps,
                "thinking_level": args.thinking,
                "max_tokens": max_tokens,
                "sampling": gen_kwargs,
                "system_prompt_file": str(args.system_prompt),
            },
        }
        print(json.dumps(dry, indent=2))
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

    try:
        processor = AutoProcessor.from_pretrained(
            args.model, local_files_only=True
        )
    except Exception as e:  # noqa: BLE001
        # Intentional catch-all: HF loader failures span many types.
        print("\nFAILED TO LOAD PROCESSOR")
        print(e)
        print(
            "\nMake sure the complete model exists in your Hugging Face cache."
        )
        sys.exit(1)

    try:
        model = Cosmos3OmniForConditionalGeneration.from_pretrained(
            args.model,
            # BF16 is the recommended starting point on modern NVIDIA GPUs.
            torch_dtype=torch.bfloat16,
            # Distribute the model across available GPU/CPU memory.
            device_map="auto",
            # Do not download anything; use the HF cache.
            local_files_only=True,
        )
    except Exception as e:  # noqa: BLE001
        # Intentional catch-all: HF loader failures span many types.
        print("\nFAILED TO LOAD MODEL")
        print("=" * 70)
        print(e)
        print("=" * 70)
        sys.exit(1)

    user_prompt = build_user_prompt(args)
    model_device = next(model.parameters()).device

    results: list[dict] = []
    for done, clip in enumerate(clips, 1):
        t0 = time.monotonic()
        rec: dict = {
            "clip": str(clip),
            "is_curling_throw": None,
            "thinking_text": None,
            "raw_answer": None,
            "input_mode_used": f"video (local, sampled at {args.fps:g} fps)",
            # the processor samples internally; count unknown
            "n_input_items": None,
            "latency_s": None,
            "finish_reason": None,
            "tokens": None,
            "truncated": None,
            "error": None,
        }
        try:
            # Media before text, per NVIDIA's reasoner prompt guide.
            content = [
                {"type": "video", "path": str(clip.resolve())},
                {"type": "text", "text": user_prompt},
            ]
            messages: list[dict[str, object]] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": content})

            torch.cuda.reset_peak_memory_stats()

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
                    gen = model.generate  # pyright: ignore[reportAttributeAccessIssue]
                    output_ids = gen(**inputs, **gen_kwargs)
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
                print("- smaller resolution")
                print("- a GPU with more VRAM")

                sys.exit(1)

            input_length = inputs["input_ids"].shape[1]

            generated_ids = output_ids[:, input_length:]
            truncated = generated_ids.shape[1] >= max_tokens
            rec["truncated"] = truncated

            response = processor.batch_decode(
                generated_ids, skip_special_tokens=True
            )[0]

            # Always try to separate a < think> block from the final answer.
            reasoning, final_answer = split_thinking(response)
            rec["thinking_text"] = reasoning
            rec["raw_answer"] = final_answer or None
            rec["finish_reason"] = "length" if truncated else "stop"
            rec["tokens"] = {
                "prompt_tokens": input_length,
                "completion_tokens": int(generated_ids.shape[1]),
                "total_tokens": input_length + int(generated_ids.shape[1]),
            }

            parsed, err = parse_model_json(final_answer)
            if err:
                rec["error"] = f"parse error: {err}"
            else:
                try:
                    j = ClipJudgmentMinimal.model_validate(parsed)
                except ValidationError as e:
                    rec["error"] = "validation error: " + "; ".join(
                        f"{'.'.join(str(x) for x in er['loc']) or '<root>'}: "
                        f"{er['msg']}"
                        for er in e.errors()
                    )
                else:
                    rec["is_curling_throw"] = j.is_curling_throw
        except Exception as e:  # noqa: BLE001
            # Intentional catch-all: the torch/transformers/av stack raises
            # many types (e.g. av.error.AVError on undecodable video); a
            # per-clip failure must be recorded, not crash the whole run.
            rec["error"] = str(e)
        rec["latency_s"] = round(time.monotonic() - t0, 2)

        results.append(rec)
        labels = {True: "YES", False: "no ", None: "?   "}
        label = labels[rec["is_curling_throw"]]
        err = f"  ERROR: {rec['error']}" if rec["error"] else ""
        print(
            f"[{done}/{len(clips)}] "
            f"{Path(rec['clip']).parent.name} -> {label} "
            f"{rec['latency_s']}s{err}"
        )

    n_yes = sum(1 for r in results if r["is_curling_throw"] is True)
    n_no = sum(1 for r in results if r["is_curling_throw"] is False)
    n_err = sum(1 for r in results if r["error"])

    base_dir = Path(args.path).resolve()
    if not base_dir.is_dir():
        base_dir = base_dir.parent
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_name = (
        f"results_{args.model.replace('/', '_')}_{args.thinking}_{ts}.json"
    )
    out_path = args.output or base_dir / out_name

    doc = {
        "run": {
            "timestamp_utc": (datetime.now(UTC).isoformat(timespec="seconds")),
            "model": args.model,
            "mode": "local",
            "fps": args.fps,
            "thinking": {"level": args.thinking},
            "sampling": gen_kwargs,
            "system_prompt_file": str(args.system_prompt),
            "n_clips": len(clips),
            "n_yes": n_yes,
            "n_no": n_no,
            "n_errors": n_err,
        },
        "results": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"\nyes={n_yes} no={n_no} errors={n_err}")
    print(f"results -> {out_path}")


if __name__ == "__main__":
    main()
