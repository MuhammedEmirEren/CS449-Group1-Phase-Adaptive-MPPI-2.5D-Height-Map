# Variant manifest 20261116T220024Z

All ten LIBERO-Spatial tasks, init states 0/1/2, seed 0: the nominal case plus 24
variants each (3 families x X/Y x +-0.05/+-0.10 m), 750 cases in `manifest.jsonl`
(one JSON row per case) with counts in `summary.json`.

| Status | Cases |
| --- | --- |
| valid | 467 (all 30 nominal cases and 437 variants) |
| invalid | 139 |
| unsupported | 144 (`target_support_is_fixture`: tasks 4/7/9, `object_only` and `coordinated_layout`) |
| error | 0 |

Every valid case was reset a second time from a fresh fixed reset and reproduced its
reset hash and every object pose exactly.

## Identity

- `manifest.jsonl` SHA-256: `650e338ddc6590836db0020697a107a383707dc37af23bdac122a785fe76d688`
- Variant configuration `configs/environment/variants.json` SHA-256:
  `44db998bc0c45c821f2a2d72cd8860525d644a095c61bc085f199f04679711b3`
- Generated 2026-11-16T22:00:24Z on macOS 15.7.4 arm64, Python 3.12.14, MuJoCo 3.8.1,
  robosuite 1.4.0, hf-libero 0.1.4, LeRobot 0.6.1, NumPy 2.2.6; 256 px cameras, 20 Hz,
  as in nominal run `20261019T210917210892Z`. About 17 minutes.
- Code: base revision `154cb625` plus the uncommitted package-2 working tree that was
  committed with this manifest (`summary.json` records `code_dirty: true`). The only
  edit after generation removed an unused import from `cases.py`.

`reset_hash` values identify starts within this runtime. On another machine, compare
`object_poses_wxyz` within the shared `1e-7` tolerance instead of the hash.

## Row fields

`case` (CaseKey), `variant_id`, `family`, `axis`, `requested_shift_m`, `status`,
`reasons`, `moved`, `realized_shift_m`, `max_realization_error_m`, `reset_hash`,
`object_poses_wxyz` (XYZ + WXYZ after placement), `checks` (table edge clearance,
deepest contact, new contact pairs, relation scores, reach, success at start,
settle drift and its excess over nominal, support predicates lost, restore and
repeat-reset results) and `seconds`. Nominal rows also carry the `baseline` used for
their task/init: contact pairs, support predicates and trial-settle drift.
