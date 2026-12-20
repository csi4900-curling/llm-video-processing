# Honors presentation outline: throw detection in professional broadcast curling footage

Talk part: ~5 minutes, technical audience, whole pipeline. Matches are referred to generically as professional wheelchair curling matches from the Beijing 2022 and Milano Cortina 2026 Paralympics. All numbers were verified against the December 2026 run results and label files in this repo.

## 1. Context and problem (~30 s)

- This is part of curling analysis software for Curling Canada.
- Teammates focus on training matches with fixed cameras. My part is professional broadcast footage, which adds switching cameras, on-ice graphics and replays. That is why this part involved so much experimentation.
- Goal: automatically find every throw in full-match recordings, each roughly 2.2 to 2.5 hours long. Tested on three matches across two Paralympics.
- Ground truth: a manual full-match review produced 377 labeled throws: 125, 128 and 124 across the three matches.

## 2. Naive first pass (~30 s)

- Split each broadcast into consecutive 10-second clips and extract 10 frames per clip at 1 fps.
- Send every clip to a local LLM and ask whether it shows a live throw. Iterated the prompt over 7 variants.
- Result on one match, all 836 clips: precision 83.8%, recall 91.2%, F1 87.3%.
- It works, but pushing roughly 2,600 clips through a VLM for three matches is wasteful, and the errors are the noisy kind. This motivated a smarter candidate-selection step.

## 3. First attempt at clip reduction: motion and the house (~30 s)

- The first idea was pixel-based: track stone movement between frames with YOLO boxes, and skip clips where the house, the target rings, is visible. The reasoning: a new throw means the stone is on open ice, away from the house.
- It worked well on one venue: it could skip 45% to 65% of clips with zero to two false skips.
- The catch: the house detector is a color mask calibrated per venue. House color changes across Olympics, and boards in the same color family tripped the mask, causing false skips and lost throws. Every new venue meant recalibration.
- So we pivoted to broadcast grammar instead: after nearly every throw, the camera switches to show the stone gliding on the ice. Camera cuts do not care about venue colors.

## 4. The scenedetect pipeline (~75 s)

The pipeline, one line per stage:

1. Camera-cut detection with pyscenedetect.
2. YOLO stone detector on the first frame of the new shot. The model is a fine-tuned curling-stone detector supplied by our supervisor.
3. Two-tier confidence gate: keep the cut when there is a lone stone box at confidence 0.70 or higher, or multiple boxes each at 0.85 or higher, capped at two boxes.
4. Deduplicate overlapping candidates.
5. Each kept cut becomes a clip: the cut frame plus the 9 seconds before it. When the clip is a throw, the full throw fits inside.

Why two tiers: the detector flags some scoreboards as stones at about 0.78 confidence, while true top-view stones sit around 0.90. A single threshold either let false positives through or dropped real throws.

Contact sheets: the 10 frames go into one numbered image, so each clip is one LLM request instead of ten. The YOLO box is drawn on the final frame so the model can locate a stone lost in same-color ice paint or graphics.

Efficiency: 2,618 clips down to 689 candidates across the three matches, 73.7% of the video removed. Per match: 836 to 221, 912 to 226, 870 to 242. About 99% of throws are kept.

## 5. Challenges and resolutions (~70 s)

One line each:

- Consecutive clips split throws in half. Fixed by anchoring clips on camera cuts.
- Ten individual images per request is a lot of tokens. Fixed with contact sheets.
- Multiple cameras, moving cameras, zooms, split screens. The prompt treats fragments across angles as one delivery.
- Broadcast errors: cuts that come too slowly, throws never shown, and throws with no camera cut at all. This costs 7 throws, 6 in one Beijing match and 1 in the Milano match. Accepted for now.
- Scoreboard false positives from the stone detector. Fixed with the confidence analysis and the two-tier gate.
- Prompting issues, each found by inspecting model errors:
  - The model trusted the clock and scoreboard stones. Both are unreliable, so the prompt tells it to ignore them.
  - Replays look like throws. The prompt gives explicit tells: a broadcast logo or transition animation covering the screen, multiple throws in one clip, scoreboard end numbers that jump.
  - Athletes guiding at the house with brooms or sticks are not throwers.
  - Name banners can occlude the release.
  - At 1 fps, a hard-thrown stone can seem to disappear between frames. The prompt accepts partial delivery sequences.
  - Stones on same-color on-ice graphics are hard to see. Fixed by drawing the YOLO box on the final frame.
- Models tested, all local: Qwen3-VL-30B-A3B-Instruct, Qwen3-VL-8B-Instruct fine-tuned, NVIDIA Cosmos3-Nano. Qwen3.8-27B at UD-Q5_K_XL was the best single-GPU result: 60 to 70 tokens per second, about 1.5 hours per full match. Qwen4-35B-A3B at UD-Q6_K_XL arrived later: same performance at 140 to 160 tokens per second. Muse-Glimmer-1.5-30B at UD-Q4_K_XL arrived last: about 10 seconds per clip (90 to 100 tokens per second); the first runs were much slower with the default 1M context and got fast after reducing it to 131k. The final runs went through `src/gpu_lb.py`, one GGUF replica per GPU behind a FastAPI balancer, so the wall-clock per match is the parallel number: Muse about 15 minutes, Qwen3.8 about 30, Qwen4 about 40. A single Muse instance on the Beijing match took ~43 min, so batching cut it to ~16. Perfect precision on all three matches, one recall miss in Milano.
- Cloud: Gemini models are expected to perform similarly or better, but they cost money. Roughly $0.75 for a full match on Gemini 4 Hydrogen.

## 6. Results (~45 s)

Funnel: 377 labeled throws, 370 survive the scenedetect stage (98.1%), and the LLM identifies 369 of those 370. The LLM stage alone, across all three matches with Muse: recall 369/370 (99.7%), precision 369/369 (100%). End to end, 97.9% of all throws. All numbers in this talk use Muse: it wins on both accuracy and speed. Qwen4-35B-A3B scores 98.9% recall and 99.5% precision at about 40 minutes per match in parallel, Muse about 15.

Per-match results, Muse-Glimmer-1.5-30B local, sheet mode, matches anonymized. The recall denominator is the throws scenedetect covered for that match; the precision denominator is the model's yes answers across all its clips:

| Match | Candidate clips | Recall | Precision |
|---|---|---|---|
| Beijing 2022, match A | 221 | 125/125 (100%) | 125/125 (100%) |
| Beijing 2022, match B | 242 | 118/118 (100%) | 118/118 (100%) |
| Milano Cortina 2026 | 226 | 126/127 (99.2%) | 126/126 (100%) |
| All three matches | 689 | 369/370 (99.7%) | 369/369 (100%) |

Tooling, one line: a PySide6 GUI wrapped the whole flow for exploration: one-click preprocessing, resumable batch classification, live precision and recall against labels. It was proof of concept, not a product focus.

## 7. Close and next steps (~15 s)

- The pipeline is validated across two Olympics with one general threshold set, never tuned per match.
- Next: scale up with new features. The first one: identify the top views after a throw and have the LLM describe what happened before and after each throw.

## Visual plan

All figures are generated under `notes/presentation/`. Rerun `notes/presentation/make_visuals.py` from the repo root to regenerate them.

- V1. Pipeline diagram: `figures/pipeline_diagram.png`. Flow: broadcast video, camera-cut detection, YOLO stone gate, clip build (cut frame plus 9 s before), contact sheet, LLM classification, throw verdict.
- V2. Throw example: `media/sheets/throw_c_001.jpg` with the verdict from `media/verdicts/throw_c_001.json` beside it (Qwen4 wording, a touch clearer than Muse's). Confidence 0.95, reason: "Frames 2-4 show the China player in throwing position with the aid extended and the stone released gliding from the hog line, followed by broadcast close-ups; frame 10 shows a lone gliding stone (green annotation box) with no house visible, and there is no replay logo or broken chronology." Verified by hand on 2026-12-19.
- V3. Replay example: `media/sheets/replay_c_122.jpg` with `media/verdicts/replay_c_122.json`. Confidence 0.95, reason: "Frame 9 shows a large silver Paralympic logo transition animation overlaid on the screen, a replay tell, and frames 1-8 show only the team standing idle with no delivery; frame 10 also has athletes visible rather than a lone gliding stone." Verified by hand on 2026-12-19.
- V4. Throw-vs-replay demo, two formats. Primary: one slide with the two sheets side by side, each verdict beside it. Backup for the demo moment: `media/gifs/throw_c_001.gif` and `media/gifs/replay_c_122.gif`, converted from the clips' full preview videos in the run dir (`cut_clips_final/.preview/`), 10 fps, 10-second loop, 960x540.
- V5. Funnel chart: `figures/funnel.png`, 377 labeled throws, 370 surviving scenedetect, 369 found by the LLM.
- V6. Clip-reduction chart: `figures/clip_reduction.png`, per match 836 to 221, 870 to 242, 912 to 226, with percent removed annotated.
- V7. LLM totals chart: `figures/llm_totals.png`, grouped bars comparing the naive consecutive-clip pass (recall 91.2%, precision 83.8%) with the camera-cut pipeline on Muse (recall 99.7%, precision 100%). Percentages only, since the clip totals differ between the two runs.
- V8. Comparison, built into the slides: naive pass F1 87.3% versus final pipeline recall 99.7% and precision 100%; Gemini $0.75 per match in the cloud.
- V9. Batch chart: `figures/throughput.png`, Muse on one Beijing match, single instance ~43 min versus batched across 2 replicas ~16 min (`elapsed_s` 2574.2 vs 937.0, concurrency 1 vs 4). The sub-half time and the reason (while one replica runs a long analysis, the other picks up several short requests) are spoken, not charted.

Source assets, if you need to go back to the runs. The Milano December run directory (name contains emoji and a full-width bar character, so quote it carefully in shells):

```
runs/China 🇨🇳 vs 🇨🇦 Canada - Wheelchair Curling Mixed Team Gold Medal Full Match ｜ Milano Cortina 2026_Dgw2SevnPKg_20261204_153514
```

Sheets and frames come from `<run>/cut_clips_final/c_001/` and `<run>/cut_clips_final/c_122/` (sheet.jpg plus frame_0001.jpg through frame_0010.jpg). Verdicts: the throw panel comes from the Qwen4 results file and the replay panel from `<run>/results_unsloth_Muse-Glimmer-1.5-30B-GGUF_on_20261219_235108.json` (see DEMO_PREFER in make_visuals.py).

Slide mockup: `slides.pptx` (5 slides, 16:9, for the middle ~4-minute segment; speaker notes carry the talking points) with a PDF preview at `slides_preview.pdf`. Structure: 1. broadcasts context, naive pass, model cards with logos and quantizations (Muse highlighted); 2. pixel pivot plus pipeline diagram; 3. throw vs. replay demo with full model JSON panels (throw: Qwen4, replay: Muse); 4. results funnel plus naive-vs-pipeline comparison; 5. clip reduction, Muse single-vs-batched throughput chart, plus Gemini cost in USD. Per-match recall and precision live in the slide 4 speaker notes. Regenerate with `.venv/bin/python notes/presentation/make_slides.py`. For Google Slides, import via File > Import slides.

## Q&A backup (not presented)

- Metric definitions, from `compute_metrics` in `src/app/batch.py`: recall is the fraction of labeled throws the model also called yes. Precision is model-yes clips that carry a throw label; an unlabeled model-yes counts as a false positive.
- Threshold provenance: the 0.70/0.85/max-2 gate comes from the confidence analysis in `src/cut_conf_test.py` (scoreboard boxes ~0.78, true top-view stones ~0.90). The pyscenedetect threshold 27 and min_scene_len 15 are library defaults.
- Prefilter study, `experiments/PREFILTER_ANALYSIS.md`: the full skip-rate frontier on the Beijing match, from 44.6% skipped with 0 false skips up to 68.9% with 10. The house detector calibration protocol, the boundary-tolerance fix for clip-edge artifacts, and the rejected stone-motion second pass. Also: the two consistent losses are side-view-only throws with no top view.
- Anchor-based alternative clip set, `src/condensed.py`, and the beta merge plus release-probe path. The default stayed scenedetect-only because it is simpler and proven; the beta recovers a few no-camera-cut throws.
- Gemini partial results: gemini-4-hydrogen answered 11/11 correctly on its first 23 clips, gemini-3.5-flash-lite 8/9 on 17 clips. Both batches were paused, so treat as indicative only.
- Naive pass details: 836 clips in frames mode with an early strict prompt variant, results at `runs/China vs Canada ｜ Wheelchair Curling Round Robin ｜ Day 1 ｜ Beijing 2022 Paralympic Winter Games_qn9tHfcimlQ_20261008_164928/results_unsloth_Qwen3.8-27B-GGUF_on_20261010_212513.json`. 22 false positives, 11 false negatives.
- Hardware, only if asked: inference ran on our own GPU machine. The tokens-per-second and minutes-per-match figures are on that hardware.