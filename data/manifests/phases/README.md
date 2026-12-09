# Phase development and pilot manifests

[`development_cases.json`](development_cases.json) records the 30 nominal cases used in the phase work. Nine strict Init 0 cases were selected for development, and 17 other strict cases were reserved for consistency checks. The provisional case and three unavailable references remain visible for diagnosis. These single-seed cases document component development.

The manifest binds the cases to the original reference index using a SHA-256 hash of canonical UTF-8 JSON with sorted keys and compact separators. Raw file checksums continue to identify exact bytes.

[`task0_pilot.json`](task0_pilot.json) records the nominal scene and a +5 cm world-X object shift for Task 0, Init 0, seed 0. The benchmark uses the realized shifts and reset evidence in the [frozen variant manifests](../variants/README.md).

[Phase integration and audit guide](../../../docs/setup/phase_integration.md)
