#!/usr/bin/env python3
"""Sweep --anchor-white-min across all runs and diff window lists.

Tests candidate anchor white minima (default 0.85, 0.87, 0.89, 0.895)
on every run — Beijing CHN/SWE and Milano Cortina (--anchor-max-stones 0
--anchor-house-max-px 15000) — and prints each build's window list diff
(by content, since win_NNN renumbers after removals) against the
manifests found on disk at start. One general value must keep the
Beijing lists identical; per-match tuning is not allowed.

House mode: --house-mode structural (default) forces the structural
aerial-house path for CHN/SWE (the parity config); --house-mode auto
sweeps their DEFAULT RGB path instead (no ring_colors.json in those
runs). MIL always resolves through its own ring_colors.json
(structural via file), so its builds are identical either way and its
/tmp caches are shared between the two variants.

Builds are cached: if /tmp/sweep_<run>[_<mode>]_<t>.json already exists
the build is skipped, so an interrupted sweep resumes where it left
off. The LAST build of each run is what stays on disk — rerun
throw_windows.py with the chosen value afterwards to finalize.

--restore-first rebuilds every run at the 0.9 baseline (in the selected
house mode) before snapshotting baselines; use after an interrupted
sweep left non-0.9 builds on disk.

Examples:
  python threshold_sweep.py
  python threshold_sweep.py --values 0.89,0.895
  python threshold_sweep.py --house-mode auto --restore-first
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent

# tag -> (run dir relative to ROOT, base extra args). The run dir names
# really do contain a fullwidth vertical bar.
RUNS: dict[str, tuple[str, list[str]]] = {
    "CHN": (
        (
            "runs/China vs Canada ｜ Wheelchair Curling Round Robin ｜ "  # noqa: RUF001
            "Day 1 ｜ Beijing 2022 Paralympic Winter Games_"  # noqa: RUF001
            "qn9tHfcimlQ_20261008_164928"
        ),
        [],
    ),
    "SWE": (
        (
            "runs/Sweden vs Canada ｜ Wheelchair Curling Round Robin ｜ "  # noqa: RUF001
            "Day 3 ｜ Beijing 2022 Paralympic Winter Games_"  # noqa: RUF001
            "4LEzcPVo2x0_20261102_223755"
        ),
        [],
    ),
    "MIL": (
        (
            "runs/China 🇨🇳 vs 🇨🇦 Canada - Wheelchair Curling Mixed Team "
            "Gold Medal Full Match ｜ Milano Cortina 2026_"  # noqa: RUF001
            "Dgw2SevnPKg_20261107_230435"
        ),
        ["--anchor-max-stones", "0", "--anchor-house-max-px", "15000"],
    ),
}


def extras(tag: str, house_mode: str) -> list[str]:
    """Extra throw_windows args for one run in the selected house mode."""
    base = list(RUNS[tag][1])
    if tag in ("CHN", "SWE") and house_mode == "structural":
        base += ["--house-mode", "structural"]
    return base


def cache_path(tag: str, t: float, house_mode: str) -> Path:
    """Cache file for one (run, threshold, house mode) build."""
    mode = "" if tag == "MIL" else f"_{house_mode}"
    name = f"/tmp/sweep_{tag.lower()}{mode}_{str(t).replace('.', '_')}.json"  # noqa: S108
    return Path(name)


def build(tag: str, t: float, house_mode: str) -> dict:
    """Build one run at white-min t; return the manifest (cached ok)."""
    rel, _ = RUNS[tag]
    cache = cache_path(tag, t, house_mode)
    if cache.is_file():
        print(f"  {tag} {t}: cached ({cache})", flush=True)
        return json.loads(cache.read_text())
    cmd = [
        sys.executable,
        str(ROOT / "throw_windows.py"),
        str(ROOT / rel),
        "--anchor-white-min",
        str(t),
        *extras(tag, house_mode),
    ]
    log = cache.with_suffix(".log")
    with log.open("w") as fh:
        subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, check=True)
    man_path = ROOT / rel / "throw_windows/manifest.json"
    shutil.copy(man_path, cache)
    return json.loads(cache.read_text())


def key(w: dict) -> tuple:
    """Content identity of a window (survives win_NNN renumbering)."""
    return (
        w["from_clip"],
        w["anchor_global_frame"],
        tuple(w["source_frames"]),
    )


def anc(g: int) -> str:
    """Global frame number as clip/frame ('clip_042/f7')."""
    c, f = divmod(g, 10)
    if f == 0:
        c, f = c - 1, 10
    return f"clip_{c:03d}/f{f}"


def diff(tag: str, base: dict, new: dict) -> None:
    """Print the window-list diff of one run vs its baseline."""
    ko = {key(w): w["window"] for w in base["windows"]}
    kn = {key(w): w["window"] for w in new["windows"]}
    rem = sorted(ko.keys() - kn.keys())
    add = sorted(kn.keys() - ko.keys())
    verdict = (
        "IDENTICAL"
        if not rem and not add
        else f"(removed {len(rem)}, added {len(add)})"
    )
    print(
        f"  {tag}: {len(base['windows'])} -> {len(new['windows'])} {verdict}",
        flush=True,
    )
    for k in rem:
        print(f"    - {ko[k]} anchor={anc(k[1])} from={k[0]}", flush=True)
    for k in add:
        print(f"    + {kn[k]} anchor={anc(k[1])} from={k[0]}", flush=True)


def main() -> None:
    """Parse args, optionally restore baselines, run and report the sweep."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--values",
        default="0.85,0.87,0.89,0.895",
        metavar="LIST",
        help="comma-separated white minima to test (default 0.85,0.87,"
        "0.89,0.895)",
    )
    parser.add_argument(
        "--house-mode",
        choices=("auto", "structural"),
        default="structural",
        help=(
            "house mode for the CHN/SWE builds: structural = forced "
            "aerial-house path (parity config, default); auto = their "
            "default RGB path. MIL always uses its ring_colors.json."
        ),
    )
    parser.add_argument(
        "--restore-first",
        action="store_true",
        help="rebuild every run at the 0.9 baseline (in the selected "
        "house mode) before snapshotting baselines; use after an "
        "interrupted sweep left non-0.9 builds on disk",
    )
    args = parser.parse_args()
    values = [float(v) for v in args.values.split(",") if v.strip()]

    if args.restore_first:
        for tag, (rel, _) in RUNS.items():
            print(
                f"== restore {tag} at white 0.9 ({args.house_mode}) ==",
                flush=True,
            )
            cmd = [
                sys.executable,
                str(ROOT / "throw_windows.py"),
                str(ROOT / rel),
                *extras(tag, args.house_mode),
            ]
            log = Path(
                f"/tmp/restore_{tag.lower()}_{args.house_mode}.log"  # noqa: S108
            )
            with log.open("w") as fh:
                subprocess.run(
                    cmd, stdout=fh, stderr=subprocess.STDOUT, check=True
                )

    # snapshot the on-disk manifests as the comparison baseline
    base: dict[str, dict] = {}
    for tag, (rel, _) in RUNS.items():
        man = ROOT / rel / "throw_windows/manifest.json"
        if not man.is_file():
            sys.exit(f"error: {man} missing — build it first")
        base[tag] = json.loads(man.read_text())
        print(
            f"baseline {tag}: {len(base[tag]['windows'])} windows", flush=True
        )

    for t in values:
        print(f"===== white-min {t} =====", flush=True)
        for tag in RUNS:
            diff(tag, base[tag], build(tag, t, args.house_mode))

    print(
        "\nNOTE: the last build per run is on disk now. Rerun "
        "throw_windows.py with the chosen value to finalize each run.",
        flush=True,
    )


if __name__ == "__main__":
    main()
