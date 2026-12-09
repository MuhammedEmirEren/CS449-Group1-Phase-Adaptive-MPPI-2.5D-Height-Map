# Original 5–10 cm variant screen

The [frozen manifest](manifest.jsonl) contains 750 cases across all ten LIBERO-Spatial tasks, three initializations, and seed 0. Each start has one nominal case and 24 requested shifts across three families, both world axes, and signed 5 cm and 10 cm offsets.

| Status | Count |
| --- | ---: |
| Valid nominal | 30 |
| Valid shifted | 436 |
| Invalid | 140 |
| Unsupported | 144 |
| Error | 0 |

The unsupported cases are object and coordinated shifts for Tasks 4, 7, and 9, whose target supports are fixed fixtures. Every valid case reproduced the same reset hash and object poses after a second fresh reset in the recorded runtime.

## Recorded identity

- **Manifest SHA-256** `12b576604a27a7c3a25255ebb543e49860ee361cb5866a8c4444c8f254dfd500`
- **Variant configuration SHA-256** `1915e7c52523421e4fc76854e22cc72047be00df398a03d05fdcac51988540f5`
- **Runtime** macOS 15.7.4 arm64, Python 3.12.14, MuJoCo 3.8.1, robosuite 1.4.0, hf-libero 0.1.4, LeRobot 0.6.1, and NumPy 2.2.6
- **Build** 2026-11-16T22:42:28Z from revision `5409b09` with recorded source changes and source file hashes in the [summary](summary.json)

## Reading the rows

Each row records the case, family and world axis, requested and realized displacement, status and reasons, moved objects, and settled object poses as XYZ plus WXYZ quaternion. It also stores bystander motion, table clearance, penetration and contact checks, language relation scores, reach bounds, start success, settlement drift, and repeat-reset results. Nominal rows carry the baseline contact, support, and drift data for their initialization.

Exact hashes apply within the recorded runtime. The paired evaluation can match poses across compatible runtimes using the shared `1e-7` tolerance. [Variant validation report](../../../../docs/reports/variants/acceptance.md)
