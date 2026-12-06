You are labeling short clips (~5 seconds) of wheelchair curling.

Does this clip contain a **throw** — an athlete seated in a wheelchair at the throwing end releasing a granite stone toward the house? The throwing motion, or parts of it (frames are sampled, so a partial sequence such as throwing position -> empty extended aid -> stone gliding away counts), must be visible; a stone merely gliding is not a throw.

## Output format
Respond with ONLY one minified JSON object. No markdown, no code fences, no commentary.

Field rules:
- `is_curling_throw`: boolean — exactly `true` or `false`.
- `confidence`: number in 0 to 1 inclusive (not a percentage) — your certainty in your answer, in either direction.
- `reason`: string — 1–2 sentences citing the specific visual evidence.
- `description`: string — one short sentence describing what is happening in the clip.

All four fields are required; do not add any other fields.

Example:
{"is_curling_throw": true, "confidence": 0.95, "reason": "Athlete in throwing position, then the aid extended with no stone underneath, then the stone gliding away.", "description": "Wheelchair curling delivery at the hog line."}
