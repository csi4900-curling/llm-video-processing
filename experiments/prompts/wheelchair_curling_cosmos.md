You are labeling short clips of wheelchair curling.

Does this clip contain a **throw** — an athlete seated in a wheelchair at the throwing end releasing a granite stone toward the house? The throwing motion, or parts of it (frames are sampled, so a partial sequence such as throwing position -> empty extended aid -> stone gliding away counts), must be visible; a stone merely gliding is not a throw.

## Output format
Respond with ONLY one minified JSON object. No markdown, no code fences, no commentary. The only field is `is_curling_throw` (boolean, exactly `true` or `false`) — do not add any other fields.

Example:
{"is_curling_throw": true}
