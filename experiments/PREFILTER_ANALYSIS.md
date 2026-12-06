# P0 prefilter — analysis breakdown & cross-match test plan

Status: 2026-10-31. Baseline match: **China vs Canada** (Beijing 2022
Paralympics, run dir `runs/China vs Canada ｜ ..._qn9tHfcimlQ_20261008_164928`),
all 836 clips, **125 labeled throws**. All numbers below are from that
match; the open question is whether they transfer to other matches/venues.

## How the rule works (`sheet_check.py`, no new model)

YOLO stone boxes (`frame_boxes.json` from `stone_motion.py --save-boxes`)
+ plain pixel checks per frame:

1. **Lone stone** — some box with no other box within `--iso-dist` px of
   its centroid (racked/house stones cluster).
2. **Top view on open ice** — ≥ `--white-min` fraction of the annulus
   around the box is white ice (min-channel > 170; ring = box to
   `--expand`× box, tuned 1.6).
3. **Target not visible** — saturated house-blue px (R<60, 90<G<180,
   B>200) in the frame center band (x ∈ [0.25W, 0.75W]). Two thresholds:
   `--house-max-px` (default 15000) marks a frame as a HOUSE FRAME
   (target visible — drives A4b/A4c disqualification); `--qual-max-px`
   (default = house-max-px) is the max blue px for a frame to count as
   QUALIFYING (lower it to demand cleaner open ice without changing what
   counts as the visible target).

Clip rules:

- **A4a (per-frame stop)** — keep clip X when X or the NEXT clip has ≥1
  qualifying frame ("go back one"). House frames simply don't count as
  qualifying; earlier frames in the same clip still do.
- **A4c (clip-level stop + boundary tolerance W)** — keep X when
  (X has ≥1 qualifying frame AND no house frame in the INTERIOR of the
  clip, i.e. frames f(W+1)–f(10−W)) OR the next clip has ≥1 qualifying
  frame. W=3 means only house frames in f4–f7 disqualify.

## The three options to test on a second match

| # | Rule | Flags (beyond defaults) | Skip (baseline) | False skips (baseline) | LLM calls |
|---|------|-------------------------|-----------------|------------------------|-----------|
| 1 | A4a tuned (safe) | *(none — current defaults: iso=200, expand=1.6, wmin=0.7, hmax=15000)* | **44.6%** (373/836) | **0** | 463 |
| 2 | A4a aggressive | `--white-min 0.95 --qual-max-px 5000` | **57.2%** (478/836) | **2**: clip_040, clip_154 | 358 |
| 3 | A4c + W=3 + aggressive | `--white-min 0.95 --qual-max-px 8000 --boundary-tol 3` | **64.7%** (541/836) | **2**: clip_040, clip_154 | 295 |

Notes:

- Option 2 was originally found at wmin=0.90/qual=5k (54.0% skip);
  raising wmin to 0.95 adds +3.1 pts at the SAME two losses, so test
  0.95 (optionally both).
- All three options are runnable now: `--boundary-tol` and the A4c rule
  variant are implemented in `sheet_check.py`. **IMPORTANT:** option 3
  keeps `--house-max-px` at its 15000 default — interior house frames
  must be measured against the "target visible" threshold, not the
  tighter qualifying one (using 8k for both adds a false skip,
  clip_091).
- The two losses in options 2/3 are **clip_040 and clip_154**: real
  throws shown only in ANGLED SIDE VIEW (no top view exists for them).
  Their frames sit exactly on the tuned thresholds (white fraction
  0.70–0.72 vs 0.7; house px 10–13k vs 15k), so option 1 keeps them and
  options 2/3 drop them. Accepted known loss, not a tuning bug.

## Commands (per new match)

```bash
# 1. one-time GPU pass (~2.5 min for 836 clips on the 3090):
python stone_motion.py runs/<run_dir> --save-boxes

# 2. options (offline, no GPU; run after labeling labels.json):
python sheet_check.py runs/<run_dir>                                       # opt 1
python sheet_check.py runs/<run_dir> --white-min 0.95 --qual-max-px 5000   # opt 2
python sheet_check.py runs/<run_dir> --white-min 0.95 --qual-max-px 8000 \
    --boundary-tol 3                                                       # opt 3
```

Output: per-clip `n_qualifying_frames` / `n_house_frames` in
`<run_dir>/sheet_check.json` + skip/false-skip summary on stdout.

## Findings that explain the numbers

**Why per-frame (A4a) skips far less than clip-level (A4b).** The
broadcast camera pans sheet → house WITHIN a single 10-s clip: 216 clips
contain both qualifying and house frames. Per-frame, the early glide
frames still count; clip-level kills all 216 — 38 of them labeled throws
(the bulk of A4b's 70 false skips at 81.1% skip).

**Boundary artifacts (why A4c needed W=3).** A4c's first cut lost 7
throws; user review showed five were boundary artifacts, not mid-clip
target views:

- clip_334/366/516 open on an angled release-end view where the
  thrower's wheelchair visually overlaps the FAR-END house ring
  (saturated blue in background, f1–f3). Indistinguishable from a real
  target by color or vertical position — only by timing.
- clip_091/346 end with the circle's top arc just entering frame
  (f9–f10); 091 also opens on the previous shot's aftermath (f1).

Ignoring house frames in the first/last W frames fixes all five:
W=1 → 59.6%/4, W=2 → 58.1%/3, **W=3 → 55.4%/2 {040,154}**. Combined
with aggressive thresholds (option 3) it reaches 64.7% at the same two
losses — better than aggressive A4a alone (57.1%).

**Aggressive frontier (A4a semantics, for reference).** 44.6%/0 →
57.1%/2 {040,154} (wmin=0.95, any hmax ≥5k) → 62.8%/7 (0.85/2k) →
66.1%/8 (0.95/2k) → 68.9%/10 (0.95/1k). Going past option 3's loss set
costs real throws (359, 099, 206, 137, 737, 215, 322, 160 at the
extremes) — no obvious win.

**Motion second-pass: rejected.** Rescuing pass-1 skips with stone
motion (R3-style) catches 040/154 but also ~300 other skipped clips
(house-view glides, cleanup moves are common): loose mp=1/ms=0 collapses
skip to ~9–11%; strict mp=3/ms=0.8 brings back 170+ clips to recover at
most 3 throws. clip_154 has only a single-pair motion run — no mp≥2
rescue can ever catch it.

**House detector calibration (Beijing 2022 specific — recalibrate per
venue).** House ring ≈ RGB (5,127,228); on-ice logo ≤ ~8k mask px;
boards fail R<60; a visible house arc ≥ ~50k (partial end-of-clip arcs
~33k). `hmax=15000` sits between logo and full house; `hmax=8000` just
above the logo. Global red/blue counts are useless (flags on wheelchair
wheels, red stone handles, scoreboard give 170k–674k "red").

**Context.** A3 shot-aligned windows (150 windows, 125/125 recall,
mean 40.6 s) remain the endgame if windowed/downsampled video input
becomes viable — they exceed the 10-image LLM cap as-is. R3 per-clip
motion (mp=1/ms=0) skips only 11.1% and stays as a fallback signal.

## Validation protocol for a new match

1. Preprocess with the same settings (10-s clips, 1 fps → 10 frames).
2. GPU pass: `stone_motion.py --save-boxes` (also gives R3 numbers).
3. Label throws in `labels.json`.
4. **Calibrate the house detector BEFORE trusting skip rates** — venue
   house color and logo footprint differ. Sample 3–5 frames with a
   clearly visible house + 3–5 mid-sheet frames; check mask px counts
   (a quick cv2 probe, same code as `house_visible`). Set
   `--house-max-px` between the logo and full-house populations
   (Beijing: 15k) and `--qual-max-px` just above the logo (Beijing:
   8k for option 3, 5k for option 2).
5. Run options 1–3; record skip rate + false-skip list vs labels.
6. Pass criteria:
   - Option 1 should lose ~0 throws on ANY match — a loss here means
     house mis-calibration or a new view pattern; investigate before
     trusting the other options.
   - Options 2/3 may lose side-view-only throws (the 040/154 pattern)
     but must not lose top-view throws.
   - Skip rates expected in a similar ballpark; if far off, recalibrate
     wmin/hmax on that match's feature distribution first.
7. Record the venue-specific thresholds that worked (extend this doc).

## Known failure modes (all matches)

- Angled side-view throws with no top view → lost by options 2/3
  (accepted), kept by option 1 only when their frames happen to clear
  the white/house thresholds.
- Throws whose release clip contains an INTERIOR house frame (target in
  view mid-clip) → lost by option 3 (and A4c variants); option 1/2 keep
  them via per-frame semantics.
- House color outside the calibrated mask → option 3's stop condition
  misfires; caught by step 4 of the protocol.
