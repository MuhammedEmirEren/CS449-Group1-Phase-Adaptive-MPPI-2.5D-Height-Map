# Variant manifest 20261116T224228Z

All ten LIBERO-Spatial tasks, init states 0/1/2, seed 0: the nominal case plus 24
variants each (3 families x X/Y x +-0.05/+-0.10 m), 750 cases in `manifest.jsonl`
(one JSON row per case) with counts in `summary.json`.

| Status | Cases |
| --- | --- |
| valid | 466 (all 30 nominal cases and 436 variants) |
| invalid | 140 |
| unsupported | 144 (`target_support_is_fixture`: tasks 4/7/9, `object_only` and `coordinated_layout`) |
| error | 0 |

Every valid case was reset a second time from a fresh fixed reset and reproduced its
reset hash and every object pose exactly.

## Identity

- `manifest.jsonl` SHA-256: `12b576604a27a7c3a25255ebb543e49860ee361cb5866a8c4444c8f254dfd500`
- Variant configuration `configs/environment/variants.json` SHA-256:
  `1915e7c52523421e4fc76854e22cc72047be00df398a03d05fdcac51988540f5`
- Generated 2026-11-16T22:42:28Z on macOS 15.7.4 arm64, Python 3.12.14, MuJoCo 3.8.1,
  robosuite 1.4.0, hf-libero 0.1.4, LeRobot 0.6.1, NumPy 2.2.6; 256 px cameras, 20 Hz,
  as in nominal run `20261019T210917210892Z`. About 17 minutes.
- Code: base revision `5409b09` plus the review fixes committed with this manifest
  (`code_dirty: true`). `summary.json` records the SHA-256 of every generating source
  file (`variants.py`, `cases.py`, `nominal.py`, the config and the builder); they
  equal the committed files.

`reset_hash` values do not depend on the process or on earlier episodes. Another
machine or library version may still render or integrate differently: compare
`object_poses_wxyz` within the shared `1e-7` tolerance there.

## Row fields

`case` (CaseKey), `variant_id`, `family`, `axis`, `requested_shift_m`, `status`,
`reasons`, `moved`, `realized_shift_m`, `max_realization_error_m`, `reset_hash`,
`object_poses_wxyz` (XYZ + WXYZ after placement), `checks` (bystander displacement,
table edge clearance, deepest contact, new contact pairs, relation scores, reach,
success at start, settle drift and its excess over nominal, support predicates lost,
restore and repeat-reset results) and `seconds`. Nominal rows also carry the
`baseline` used for their task/init: contact pairs, support predicates, poses after
the extra settle and trial-settle drift.
