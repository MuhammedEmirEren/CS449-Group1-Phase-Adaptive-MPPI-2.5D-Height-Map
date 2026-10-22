# Phase development cases and pilot requests

`development_cases.json` freezes the 30 recorded cases against the exact original
reference-index canonical JSON SHA-256. It assigns nine strict init-0 cases to development and
17 other strict cases to consistency checks. The one provisional case is
development-only; three unavailable references remain diagnostic cases.
The manifest predates phase threshold tuning. It is a limited single-seed split,
not an independent benchmark or a claim of unseen-task generalization.

`reference_index_content_sha256` hashes UTF-8 canonical JSON (sorted keys,
compact separators), so Git's Windows/Linux newline conversion cannot invalidate
the frozen selection. Original raw-file checksums still hash exact bytes.

`task0_pilot.json` freezes two requests: nominal and object-only +0.05 m world X,
both task 0 init 0 seed 0. It explicitly contains no validated realized shift,
reset hash or validity evidence. These requests must pass step-2 semantic and
physical validation before real online comparisons. They are not valid cases
merely because they are listed here.

The original collection, successes, replay reports and reference decisions are
unchanged. See [the integration guide](../../../docs/setup/phase_integration.md).
