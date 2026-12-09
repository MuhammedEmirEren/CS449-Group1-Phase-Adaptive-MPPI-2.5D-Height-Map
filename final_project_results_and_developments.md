# CS449 Group 1 experiment and implementation record

## 1. Project overview

**Phase-Adaptive MPPI with 2.5D Height-Map Costs for Adapting VLA Trajectories to Spatial Variations.** The project tests whether an online controller can adapt a stored OpenVLA-OFT demonstration to changes in bowl and plate placement in LIBERO-Spatial. It compares replay, fresh policy inference, phase-adaptive and full-space sampling, and two selectors that decide when to plan. Task success is the native LIBERO predicate. The team is **Ata Eren Kılıç, Muhammed Emir Eren, Serdar Kara, Sude Ergün, and Yusuf Yiğit Korkmaz**.

The 5–10 cm archive reports **9/108** for replay, **78/108** for fresh OFT, **106/108** for original phase-adaptive MPPI, **100/108** for readiness-based selective MPPI and **102/108** for Gemini Decision 1. The completed 15–20 cm benchmark reports **0/45** for nominal replay, **5/45** for fresh OFT, **41/45** for original MPPI, **39/45** for readiness and **39/45** for Gemini. [Standalone replay archive][large_replay] The separate 45-case architectural and sampling suite uses difficult **5–10 cm** scenes.

**Evidence snapshot, 9 December 2026.** Live GitHub `main` was `352b79d`, including Serdar's `gemini-decision-1` branch at `69f473f`. The local checked-out `main` was `deb2c1d` with in-progress edits. The other local worktree was `codex/large-shift-fresh-vla` at `9eb5df1`. The audit used an isolated bare repository, GitHub PR metadata and the existing files, ZIP manifests, UI status snapshots and traces in the project. The later requested pull fetched new remote-tracking refs and Git aborted the fast-forward on overlapping edits. UI observations below come from the source and saved snapshots. The live browser state was unavailable. [GitHub history][remote] · [Interim report][interim]

## 2. Chronological development

| Date | Work and preserved evidence |
| --- | --- |
| 19–20 Oct | Shared data contracts, pinned OpenVLA-OFT setup, 30 nominal trials, replay audit, provisional Task 5 reference and Git LFS archive. `a0b372d`, `933cfdb`, `130993a`, `40eb933`, `2ce88fc`. |
| 22–26 Oct | Integration contracts and blocked-gate audit, Ata's live FSM and guards, Serdar's geometry/clearance implementation and offline validation, Yiğit's live height-map/refresh integration. `80034d6`, `c073549`, `6f631bb`, `44ed9b0`, `81ffff2`. |
| 6–16 Nov | Recorded-data MPPI diagnostic, Sude's offline annotation, masks and alignment, manual video review, then live grasp/alignment integration. `d848b7d`, `33080af`, `6f8aabb`, `ac27f80`, `221835d`, `ea9278d`, `154cb62`. |
| 17–19 Nov | Full scene manifest, reset/evaluator and live map checks; native smoke runs, grasp/reference-tail and placement tuning, Colab fresh OFT, resumable local campaign, matched 108-case archive and Task 7 retest. `5409b09`, `1e4c4c2`, `a380adc`, `56de07f`, `c91a501`, `c5dda83`. |
| 23 Nov, interim boundary | The PDF reports the 324 scored trials on 108 scenes. On the same date, the separate forward-reuse branch tested native rollout reuse and opt-in caches. The PDF calls redundant forward calls remaining work, so the branch measurements are recorded as the interim-period follow-up. `ae3741e`–`e14f5d4`. |
| 27–30 Nov | New large-shift screening and frozen 45-case plan, initial rule-based selective MPPI, Task 7 selective investigation, improved readiness detector and held-out evaluation, plus Ata's six-axis comparator. `1ccea3c`, `841ef9d`, `b1688b6`, `b855a39`, `f9b166c`, `a6489c5`, `fce1b17`. |
| 1–3 Dec | Ata's small/large campaign archives. Full-space, matched warm-start, cold-start and reference-free saved in batches, with the final cold-start five archived from the verified local run. `90b7e77`–`f0fbd72`, `c8f3c8c`–`cbecf66`, `cea2b07`, `d212232`, `797360b`, `deb2c1d`. |
| 4–6 Dec | Yiğit's elapsed-step alignment and sampling-budget evaluations, Sude's clearance and nominal-deviation ablations. `f3b7112`, `70a0155`, `30a16a9`, `676e0f8`, `5d3c62d`. [PR 11][pr11] · [PR 12][pr12] · [PR 13][pr13] |
| 9 Dec | Standalone nominal replay on the frozen 45 large-shift scenes, with completed five-method comparison and separately rendered execution clips. [Replay archive][large_replay] |
| 9 Dec | Fresh OFT on all 45 large shifts and Serdar's Gemini pilots, Decision 1 implementation, inspector integration and final 153-case archive. `02585a5`, `e0ea108`, `c4a3ccf`, `9eb5df1`, `00cd006`, `a7a8bcd`, `74d839b`, `8a8f889`, `69f473f`. [PR 14][pr14] |

## 3. Complete experiment inventory and status

The consolidated ledger table reports **selected** scenes, **scored** native episodes and successes/failures. Timings are per scored episode and in seconds. Median and mean include scored failures. Workload columns are cohort totals. Ledger candidate and hypothetical-step counters can include isolation preflight and detector work. MPPI-only counters are shown separately where available. A zero in a replay or OFT row means no MPPI work. An em dash denotes an unavailable or inapplicable measurement. The 320-control-action episode cap applies to the principal comparisons. Earlier development details and diagnostics follow in §4 and Appendix C.

| Experiment / method | Selected | Scored | S | F | Success | Wall s mean / med | Plan s mean / med | Candidates Σ | Hyp. steps Σ | Real steps Σ | K/H/workers | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 108 · Replay | 108 | 108 | 9 | 99 | 8.3% | 2.38 / 1.96 | 0.00 / 0.00 | 0 | 0 | 10,366 | — | [1](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108/ledger.jsonl) |
| 108 · Fresh OFT | 108 | 108 | 78 | 30 | 72.2% | 22.39 / 14.86 | 0.00 / 0.00 | 0 | 0 | 17,902 | — | [2](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108/ledger.jsonl) |
| 108 · Original phase-adaptive | 108 | 108 | 106 | 2 | 98.1% | 295.99 / 329.00 | 273.39 / 306.18 | 582,368 | 4,385,679 | 15,290 | 32/5/8 (25), 48/8/4 (3), 48/8/8 (80) | [3](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108/ledger.jsonl) |
| Task 7 · original | 7 | 7 | 0 | 7 | 0.0% | 181.05 / 180.31 | 167.47 / 166.86 | 18,508 | 147,924 | 735 | 48/8/8 | [4](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108/audit/initial-task7-mppi.jsonl) |
| Task 7 · tuned | 7 | 7 | 7 | 0 | 100.0% | 156.56 / 150.77 | 136.30 / 131.46 | 23,356 | 116,603 | 990 | 32/5/8 | [5](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108/ledger.jsonl) |
| Init 0 · deferred fresh OFT | 13 | 13 | 13 | 0 | 100.0% | 14.68 / 14.87 | 0.00 / 0.00 | 0 | 0 | 1,329 | — | [6](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108/audit/deferred-fresh-vla.jsonl) |
| 108 · readiness selective | 108 | 108 | 100 | 8 | 92.6% | 142.71 / 153.74 | 125.14 / 135.65 | 531,894 | 3,999,368 | 15,051 | 32/5/8 (25), 48/8/4 (3), 48/8/8 (80) | [7](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-selective/ledger.jsonl) |
| 45 large · replay | 45 | 45 | 0 | 45 | 0.0% | 2.69 / 2.70 | 0.00 / 0.00 | 0 | 0 | 4,408 | — | [Replay ledger](data/evaluation/libero-spatial-45-large-shifts-nominal-replay/ledger.jsonl) |
| 45 large · fresh OFT | 45 | 45 | 5 | 40 | 11.1% | 102.13 / 106.06 | 0.00 / 0.00 | 0 | 0 | 13,564 | — | [9](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-45-large-shifts-fresh-vla/README.md) |
| 45 large · original phase-adaptive | 45 | 45 | 41 | 4 | 91.1% | 86.16 / 88.39 | 69.37 / 71.68 | 143,444 | 715,219 | 5,534 | 32/5/8 | [10](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-45-large-shifts/ledger.jsonl) |
| 45 large · readiness selective | 45 | 45 | 39 | 6 | 86.7% | 79.98 / 82.98 | 63.85 / 66.47 | 136,413 | 680,226 | 5,692 | 32/5/8 | [11](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-45-large-shifts-selective/ledger.jsonl) |
| 108 · Gemini | 108 | 108 | 102 | 6 | 94.4% | 109.24 / 116.74 | 94.44 / 101.06 | 554,770 | 4,174,245 | 15,246 | 32/5/8 (25), 48/8/4 (3), 48/8/8 (80) | [12](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/gemini-decision-1/shift-5-10cm/ledger.jsonl) |
| 45 large · Gemini | 45 | 45 | 39 | 6 | 86.7% | 65.68 / 65.45 | 51.19 / 51.30 | 136,013 | 678,237 | 5,629 | 32/5/8 | [13](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/gemini-decision-1/shift-15-20cm/ledger.jsonl) |
| 45 hard · historical replay | 45 | 45 | 2 | 43 | 4.4% | 2.55 / 2.05 | 0.00 / 0.00 | 0 | 0 | 4,507 | — | [14](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-full-space/ledger.jsonl) |
| 45 hard · historical fresh OFT | 45 | 45 | 15 | 30 | 33.3% | 34.50 / 39.50 | 0.00 / 0.00 | 0 | 0 | 12,191 | — | [15](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-full-space/ledger.jsonl) |
| 45 hard · historical phase-adaptive | 45 | 45 | 44 | 1 | 97.8% | 272.73 / 308.88 | 250.51 / 288.68 | 223,108 | 1,620,175 | 6,285 | 32/5/8 (15), 48/8/4 (1), 48/8/8 (29) | [16](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-full-space/ledger.jsonl) |
| 45 hard · full-space | 45 | 45 | 38 | 7 | 84.4% | 175.39 / 182.25 | 151.26 / 157.09 | 167,508 | 816,878 | 5,525 | 32/5/8 | [17](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-full-space/ledger.jsonl) |
| 45 hard · warm rerun | 45 | 45 | 40 | 5 | 88.9% | 143.37 / 147.22 | 122.13 / 126.43 | 135,540 | 675,797 | 5,389 | 32/5/8 | [18](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-phase-ablation/warm-start/ledger.csv) |
| 45 hard · cold checkpoint | 45 | 40 | 33 | 7 | 82.5% | 134.87 / 145.45 | 115.14 / 123.81 | 119,392 | 595,236 | 4,768 | 32/5/8 | [19](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-phase-ablation/cold-start/batches/21-40.json) |
| 45 hard · cold final | 45 | 45 | 37 | 8 | 82.2% | 137.71 / 145.80 | 117.57 / 125.21 | 134,356 | 669,854 | 5,344 | 32/5/8 | [Completed ledger](data/evaluation/libero-spatial-108-phase-ablation/cold-start/ledger.csv) |
| 45 hard · reference-free | 45 | 45 | 0 | 45 | 0.0% | 161.73 / 157.99 | 139.50 / 136.90 | 150,484 | 752,060 | 6,001 | 32/5/8 | [21](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-phase-ablation/reference-free/ledger.csv) |
| 45 hard · physical alignment paired rerun | 45 | 45 | 40 | 5 | 88.9% | 68.94 / 65.83 | 55.32 / 52.19 | 135,540 | 675,794 | 5,390 | 32/5/8 | [22](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-phase-ablation/elapsed-reference/ledger.csv) |
| 45 hard · elapsed alignment | 45 | 45 | 37 | 8 | 82.2% | 83.57 / 76.56 | 66.77 / 60.62 | 181,620 | 905,978 | 6,831 | 32/5/8 | [23](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-phase-ablation/elapsed-reference/ledger.csv) |
| 45 hard · no height map | 45 | 45 | 43 | 2 | 95.6% | 288.77 / 303.53 | 278.44 / 293.49 | 139,956 | 697,736 | 5,434 | 32/5/1 | [24](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-phase-ablation/no-heightmap/ledger.jsonl) |
| 45 hard · no nominal-deviation cost | 45 | 45 | 42 | 3 | 93.3% | 306.77 / 327.37 | 281.14 / 302.20 | 138,068 | 688,462 | 5,431 | 32/5/1 | [25](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-phase-ablation/no-nominal-cost/ledger.jsonl) |
| 45 hard · budget K=4 full-space | 45 | 45 | 41 | 4 | 91.1% | 45.57 / 46.95 | 30.05 / 30.90 | 26,992 | 132,137 | 6,984 | 4/5/8 | [26](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-sampling-budget/ledger.csv) |
| 45 hard · budget K=4 phase-adaptive | 45 | 45 | 40 | 5 | 88.9% | 42.21 / 42.95 | 27.61 / 27.84 | 22,544 | 112,154 | 6,617 | 4/5/8 | [27](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-sampling-budget/ledger.csv) |
| 45 hard · budget K=8 full-space | 45 | 45 | 38 | 7 | 84.4% | 54.37 / 52.83 | 38.37 / 36.61 | 49,372 | 241,493 | 6,506 | 8/5/8 | [28](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-sampling-budget/ledger.csv) |
| 45 hard · budget K=8 phase-adaptive | 45 | 45 | 43 | 2 | 95.6% | 49.73 / 49.49 | 34.59 / 34.29 | 40,604 | 202,268 | 6,164 | 8/5/8 | [29](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-sampling-budget/ledger.csv) |
| 45 hard · budget K=16 full-space | 45 | 45 | 40 | 5 | 88.9% | 60.19 / 59.76 | 45.07 / 44.61 | 96,516 | 472,961 | 6,345 | 16/5/8 | [30](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-sampling-budget/ledger.csv) |
| 45 hard · budget K=16 phase-adaptive | 45 | 45 | 39 | 6 | 86.7% | 53.49 / 54.53 | 39.65 / 40.38 | 72,356 | 360,619 | 5,719 | 16/5/8 | [31](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-sampling-budget/ledger.csv) |
| 45 hard · budget K=32 full-space | 45 | 45 | 40 | 5 | 88.9% | 73.03 / 70.67 | 59.08 / 56.92 | 173,012 | 843,785 | 5,656 | 32/5/8 | [32](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-sampling-budget/ledger.csv) |
| 45 hard · budget K=32 phase-adaptive | 45 | 45 | 40 | 5 | 88.9% | 64.45 / 65.73 | 51.27 / 51.93 | 135,540 | 675,794 | 5,390 | 32/5/8 | [33](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-sampling-budget/ledger.csv) |
| Small holdout · original | 20 | 20 | 19 | 1 | 95.0% | 149.54 / 152.57 | 128.49 / 131.34 | 64,560 | 322,043 | 2,437 | 32/5/8 | [34](outputs/benchmarks/selective-readiness-holdouts/small/ledger.jsonl) |
| Small holdout · readiness | 20 | 20 | 18 | 2 | 90.0% | 140.92 / 142.12 | 121.06 / 123.34 | 59,435 | 296,582 | 2,471 | 32/5/8 | [35](outputs/benchmarks/selective-readiness-holdouts/small/ledger.jsonl) |
| Large holdout · original | 8 | 8 | 8 | 0 | 100.0% | 159.73 / 162.50 | 137.59 / 139.93 | 27,424 | 136,804 | 1,016 | 32/5/8 | [36](outputs/benchmarks/selective-readiness-holdouts/large/ledger.jsonl) |
| Large holdout · readiness | 8 | 8 | 8 | 0 | 100.0% | 150.00 / 150.74 | 128.38 / 127.69 | 25,800 | 128,632 | 1,048 | 32/5/8 | [37](outputs/benchmarks/selective-readiness-holdouts/large/ledger.jsonl) |
| selective-smoke-v1 · initial gate (runtime error) | 5 | 0 | 0 | 0 | — | — | — | — | — | — | 32/5/8 | [38](outputs/benchmarks/selective-smoke-v1/ledger.jsonl) |
| selective-smoke-v2 · nominal replay | 5 | 5 | 1 | 4 | 20.0% | 2.44 / 2.31 | 0.00 / 0.00 | 0 | 0 | 449 | — | [39](outputs/benchmarks/selective-smoke-v2/ledger.jsonl) |
| selective-smoke-v2 · original | 5 | 5 | 4 | 1 | 80.0% | 99.61 / 103.74 | 72.14 / 74.14 | 4,004 | 19,956 | 631 | 8/5/8 | [40](outputs/benchmarks/selective-smoke-v2/ledger.jsonl) |
| selective-smoke-v2 · initial gate | 5 | 5 | 3 | 2 | 60.0% | 90.81 / 97.31 | 57.93 / 66.41 | 3,069 | 15,266 | 564 | 8/5/8 | [41](outputs/benchmarks/selective-smoke-v2/ledger.jsonl) |
| selective-readiness-k08 · nominal replay | 5 | 5 | 1 | 4 | 20.0% | 1.81 / 1.79 | 0.00 / 0.00 | 0 | 0 | 449 | — | [42](outputs/benchmarks/selective-readiness-k08/ledger.jsonl) |
| selective-readiness-k08 · original | 5 | 5 | 4 | 1 | 80.0% | 90.38 / 96.36 | 65.28 / 69.66 | 4,004 | 19,956 | 631 | 8/5/8 | [43](outputs/benchmarks/selective-readiness-k08/ledger.jsonl) |
| selective-readiness-k08 · readiness | 5 | 5 | 4 | 1 | 80.0% | 85.32 / 90.46 | 62.96 / 67.25 | 3,689 | 18,393 | 630 | 8/5/8 | [44](outputs/benchmarks/selective-readiness-k08/ledger.jsonl) |
| selective-readiness-k32 · nominal replay | 5 | 5 | 1 | 4 | 20.0% | 2.01 / 1.68 | 0.00 / 0.00 | 0 | 0 | 449 | — | [45](outputs/benchmarks/selective-readiness-k32/ledger.jsonl) |
| selective-readiness-k32 · original | 5 | 5 | 4 | 1 | 80.0% | 138.84 / 143.68 | 119.40 / 123.30 | 13,300 | 66,419 | 523 | 32/5/8 | [46](outputs/benchmarks/selective-readiness-k32/ledger.jsonl) |
| selective-readiness-k32 · readiness | 5 | 5 | 4 | 1 | 80.0% | 127.24 / 132.29 | 109.63 / 114.84 | 12,218 | 61,004 | 530 | 32/5/8 | [47](outputs/benchmarks/selective-readiness-k32/ledger.jsonl) |
| Original evaluator · all_tasks | 750 | 378 | 52 | 326 | 13.8% | 3.08 / 3.02 | 0.00 / 0.00 | 0 | 0 | 36,899 | — | [48](https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/docs/reports/evaluation/all_tasks/ledger.csv) |

| Evidence outside the consolidated episode table | Verified status |
| --- | --- |
| Nominal recording and replay verification | Complete. 30 attempts, 28 original successes, 26 strict verified references. Nominal metrics and exclusions in §4. |
| Case manifest, reproducibility, and map validation | Complete for the published checks. Small manifest 750 candidates and 466 valid starts. Large screen 384 candidates and 45 frozen starts. Recorded, live and settled-map checks in §4. |
| Phase contract, annotation, mask and alignment checks | Portable audit preserved its blocked gates. Later offline annotation completed 30/30, with 16 manual reviews and scope defined in §4. |
| Initial native planner and parameter tuning | Completed pilots and failed attempts, including reference-tail, temperature, grasp, placement and native-parity checks. Broad 720-candidate early sweep remains partial. Appendix C. |
| Native rollout efficiency and cache parity | Matched single-scene measurements. §10 and Appendix C. |
| Five Gemini Decision 1 development pilots | Complete on six disjoint scenes per option. Archived threshold and measurement results in §9. |
| Superseded Gemini development | Source guide documents older text-generation pilots and the pre-LIFT-fix freeze and first three final attempts. Complete raw historical metrics were unavailable. §9. |
| IOC-learned weights | Requested experiment. No implementation, learned weight vector or scored ledger located in the evidence. §16. |
| Large-shift nominal replay | Complete on the frozen 45. All recorded action prefixes reproduced exactly. See §6 and the [reset audit][large_replay_reset]. |

## 4. Initial experiments and pre-interim results

### Nominal OpenVLA-OFT collection and verification

The 19 October run used ten LIBERO-Spatial tasks, three predefined starts each, seed 0, 320 actions and an approximately 20 Hz simulation/control recording. The published model is `moojink/openvla-7b-oft-finetuned-libero-spatial` revision `6d0231a` with `libero_spatial_no_noops` normalization. The recorder stores two camera views, proprioception, simulator and object states, raw and executed action chunks, reset metadata and timings. The inference/replay evaluator consumes chunks of eight actions. Collection, open-loop replay and reference admission are separate outcomes.

| Cohort | Attempted / complete | Original native success | Strict verified replay |
| --- | ---: | ---: | ---: |
| Task 0 | 3 / 3 | 3/3 | 2/3 |
| Tasks 1, 2, 3, 4, 6, 7, 8 and 9 | 24 / 24 | 24/24 | 24/24 |
| Task 5 | 3 / 3 | 1/3 | 0/3 |
| Total | 30 / 30 | **28/30 (93.3%)** | **26/30 (86.7%)** |

Task 0 Init 2 achieved native success but exceeded the `1e-7` initial-pose tolerance. Task 5 Init 0/1 failed the original runs. Init 2 was the third Task 5 run and succeeded in the recording but did not qualify as a strictly verified replay. It was accepted explicitly as a **provisional** development reference. The audit uses a 3 mm EE coordinate replay tolerance and guards the termination/success semantics separately. The archive carries 470 data files and their integrity inventory. [Nominal manifest][nominal] · [Recorder setup][recorder]

### Shift generation and earliest open-loop replay

The 16 November plan enumerated ten tasks × three inits × (nominal + three shift families × eight signed magnitudes/directions) at seed 0. The 750 entries contain 466 valid (30 nominal, 436 shifted), 140 invalid and 144 unsupported starts. ±5 and ±10 cm shifts are on world X or Y. `object_only` moves the bowl, `goal_only` moves the plate, and `coordinated_layout` moves the configured role set together. Validation rechecks settling, support, penetrations, contact changes, bystander motion, workspace bounds and language-relevant spatial relations. Fixture-supported bowls account for unsupported object/layout shifts on Tasks 4, 7 and 9. All 466 valid starts reproduced their reset hashes and object poses in the manifest validation runtime. Reversed order and intervening rollouts were tested on representative cases.

Yiğit's macOS arm64 replay evaluator scored **52/378** completed trials (13.8%; task-weighted 13.1%). Other records were 140 invalid, 144 unsupported and 88 skipped for reference eligibility. All 326 scored failures exhausted the reference. Every scored reset matched its manifest hash. The Task 0 first and repeat runs each scored 6/30 (24 failures, 28 invalid, 17 skipped out of 75 selected), with no outcome, step or start/end-hash differences across the 75 records. Trial timing distributions for the two Task 0 audits are unavailable in the published summaries.

| Group in 750-entry run | Replay successes / scored |
| --- | ---: |
| Nominal | 21/26 |
| Shifted, pooled | 31/352 |
| 5 cm / 10 cm | 24/210 / 7/142 |
| Object only / goal only / coordinated | 5/75 / 2/161 / 24/116 |
| Task 0 / 1 / 2 / 3 / 4 | 6/30 / 8/60 / 6/38 / 11/69 / 1/24 |
| Task 5 / 6 / 7 / 8 / 9 | 0/0 / 6/56 / 3/24 / 9/53 / 2/24 |

Five strictly verified Linux-collected nominal references lost native replay success on macOS, despite small starting pose discrepancies. Replay ended before the bowl settled sufficiently on the plate for native success. The mock fresh-VLA dispatch test used recorded OFT chunks and reproduced replay on the tested nominal and shifted starts. This test establishes evaluator integration. Actual fresh GPU inference is in the Colab cohorts in §5 and §6. [Variant acceptance][variants] · [Evaluator acceptance][evaluator]

### Phase and clearance validation

| Experiment / owner evidence | Settings and observed outcome |
| --- | --- |
| Integration contracts and portable audits, Emir with WP03 | `80034d6` froze phase selection and validated manifest/contract plumbing. Strict and provisional development reports selected 30 records (26 verified, 3 unavailable, 1 provisional), with 0 semantic case executions while the component provider/configurations were still pending. Local `outputs/phases/integration_20261022_*` preserves pilot, verified and development audits. |
| Live FSM, Ata | Phase progression, observations, targets, grasp/possession guards and integration tested through `tests/test_phase_fsm.py` and `tests/test_phase_targets.py`. The live FSM detects task geometry, contact and co-motion. [PR 2][pr2] · [PR 3][pr3] |
| Annotation, mask and progress alignment, Sude | 30/30 annotated in both strict and provisional runs, zero illegal transitions and errors, 26 strict segment tables (27 with provisional opt-in). Self-alignment found the true index at 99.4–100% per phase on strict references. Of 16 visual reviews, 15 confirmed and one corrected. 14 were unreviewed. LIFT median was only three actions, in part because grasp confirmation follows movement onset. [PR 6][pr6] · [Annotation review][annotation] |
| Offline geometry and clearance, Serdar | 30/30 episodes, zero hard-check failures. 5 mm cells, 200 × 240, about 50 ms/build in the logged test. 420/420 synthetic translations passed (≤3 mm footprint error). All 49 measured vertical-offset candidate ordering checks were monotone. Nominal phase/contact results and unsupported undercuts were retained. [Height-map acceptance][maps] |
| Live height maps and refresh, Yiğit with Serdar's map | Six recorded cases on macOS arm64, map reset parity and exact refresh, tabletop/stove/cabinet/rim diagnostics, side-by-side camera overlays. 436/436 valid settled shifted starts passed: 1,030 moved footprints, ≤4.22 mm max error, all 436 refreshed maps equaled a fresh build. One replay per covered task/family, 24 trials and 2,976 steps, zero stale cells and 5/24 native replay successes. The support/contact check logged 14 other-object false negatives and one false positive. Misses were side contacts. [PR 7][pr7] · [Shifted map evidence][maps_shift] |
| Recorded-data MPPI core, Emir | K=64/H=12 diagnostic on 10 nominal fixture rows: 9 optimized, Task 4 returned `all_candidates_invalid` as expected. Recorded-input and isolation acceptance is distinct from native closed-loop performance. Native rollout preflight later checked candidate order independence and preserved the live snapshot. [Recorded MPPI checks][core_checks] |

### Native pilots, tuning and first 108-case publication

The local early two-case K=4/H=3 comparison gave 1/2 replay and 0/2 MPPI. Early K=64/H=12 native attempts exposed short reference tails and wrong-motion handoffs. A Task 0 default run stopped after 12 actions. Colder MOVE_ABOVE and tail-hold changes extended execution but still failed several early runs. A late Task 1 seating recovery succeeded, and Task 3/7 reference-prefix retests produced success after earlier failures. These single-case probes use different caps, recordings, stage prefixes or rollout settings. The saved experimental directories and metrics appear in Appendix C. The early frozen-variant sweep checkpoint contains five native failures and five invalid rows from a 720-candidate plan, with four reference-horizon failures and one stall.

Task 5 provisional tuning covered gate, settle, seated and steady-grasp variants (four failed development probes). The archived Task 5×10 supplement used the demonstrated pickup and a special grasp verification profile, and ultimately returned replay 0/10, fresh 4/10, MPPI 8/10. The early 19 November checkpoint records 80/98 Init 0 cases (replay 8/80, fresh 61/80, MPPI 73/80) with the remaining early-task cases pending, and Task 7 at 0/7. [Task 5 / Init 0 checkpoint](outputs/benchmarks/checkpoints/task5-rim-grasp-k48-checkpoint.md)

The live plate transport prior biases horizontal actions toward the shifted plate. The rim-grasp profile preserves the demonstrated approach/close for provisional Task 5 where authorized. Live grip state, seating/descent guards and a phase-approved reference hold let the controller continue after the archived slice ends. Those changes, camera-free private rollout workers, and replay-based video export already appear in the interim-era implementation. The initial 7 Task 7 MPPI runs stalled, while the tuned version with K=32/H=5, motion-phase holds and live transport prior disabled succeeded on all 7. That is a targeted retest after observing failures. Substituting the original seven outcomes gives **99/108** for the published membership with the older Task 7 results (derived). The 108-case mixed-budget result in the interim report uses the tuned records. [108 archive][small] · [Interim report][interim]

## 5. Main benchmark results, 5–10 cm

The final published membership is 98 Init 0 scenes and ten Task 5 Init 2 provisional scenes, all seed 0. The original Init 0 fresh OFT selection was 111 scenes. The team deferred 13 already-solved OFT cases from the remaining local MPPI/replay queue, leaving 98. Their preserved OFT results imply 87/111 native fresh successes on the original Init 0 selection (derived as 74 + 13). This outcome-dependent deferral matters when generalizing the 108-case comparison. Both Task 4 and unvalidated placements are excluded. Each variant uses a signed ±5 or ±10 cm displacement on a single world axis. Family memberships and every case appear in §6 and Appendix A.

The original MPPI archive uses K48/H8 on 83 cases, K32/H5 on 18 late Task 0/1 cases, and tuned K32/H5 on seven Task 7 cases. Three K48/H8 cases recorded four workers and the remaining 105 recorded eight. Replay and MPPI used a common stored trajectory per case. Fresh OFT inferred from the shifted scene on Colab. Across all 108, original vs fresh outcomes were 77 both, 29 original only, 1 fresh only and 1 neither. Native replay succeeded on nine; all nine were also solved by original MPPI. §10 shows the reset comparison. [108 archive][small] · [Interim report][interim]

## 6. Spatial robustness, including the 15–20 cm cohort

The large benchmark froze five cases per supported task (0, 1, 2, 3, 5, 6, 7, 8, 9), all seed 0. Task 5 uses provisional Init 2; Task 2 `goal_only/x+0.15` uses verified Init 1, and the other 39 use Init 0. The screen tried signed endpoint shifts first and whole-centimeter intermediate displacements on Tasks 2, 7 and 9 where necessary. Of 384 screened entries, 79 were valid, 205 invalid, 96 unsupported and 4 errors, summing across the archived screening summary. The 45 were chosen before policy outcomes from the valid, repeat-checked starts. The frozen reset and pose commitments are shared by the four archived large-shift policies.

Original and readiness MPPI use K=32/H=5, eight camera-free workers, 320 steps and `remaining-k32-h5.json`; Gemini follows the same archived per-case budget. Fresh OFT on a Colab L4 produced 5/45 successes, all 45 traces and 12 failure clips. Four of the five OFT successes were also original MPPI successes. OFT alone succeeded on one, original MPPI alone succeeded on 37 and both failed on three. The completed standalone replay score is **0/45**. All 45 trials stopped at the end of the nominal action sequence with no native success. Mean/median episode wall time was **2.69/2.70 s** (simulation only 2.11/2.12 s). Video rendering is outside those timings. [Frozen plan][frozen_large] · [Original][large] · [Readiness][large_select] · [Fresh OFT][large_of]

Cells below give **successes / scored (rate) · median episode wall seconds · median ledger candidate sequences**. The percentages are rounded. Each grouping repeats the same episodes.

### Small shifts

| Group | Cases | Replay | Fresh OFT | Original | Readiness | Gemini |
| --- | --- | --- | --- | --- | --- | --- |
| Task 0 | 9 | 1/9 (11%) · 1.5 · 0 | 8/9 (89%) · 12.8 · 0 | 9/9 (100%) · 138.7 · 3,140 | 8/9 (89%) · 81.6 · 2,949 | 9/9 (100%) · 62.2 · 2,981 |
| Task 1 | 11 | 0/11 (0%) · 1.9 · 0 | 6/11 (55%) · 16.8 · 0 | 11/11 (100%) · 161.2 · 3,588 | 11/11 (100%) · 87.1 · 3,333 | 11/11 (100%) · 68.7 · 3,461 |
| Task 2 | 11 | 1/11 (9%) · 1.7 · 0 | 10/11 (91%) · 14.0 · 0 | 11/11 (100%) · 322.2 · 6,052 | 11/11 (100%) · 146.4 · 5,525 | 11/11 (100%) · 120.7 · 5,621 |
| Task 3 | 22 | 4/22 (18%) · 1.8 · 0 | 17/22 (77%) · 12.3 · 0 | 22/22 (100%) · 336.7 · 5,836 | 21/22 (95%) · 162.5 · 4,974 | 22/22 (100%) · 121.2 · 5,573 |
| Task 5 | 10 | 0/10 (0%) · 2.1 · 0 | 4/10 (40%) · 40.4 · 0 | 8/10 (80%) · 192.0 · 2,572 | 4/10 (40%) · 107.4 · 2,740 | 4/10 (40%) · 72.4 · 2,740 |
| Task 6 | 17 | 2/17 (12%) · 2.0 · 0 | 13/17 (76%) · 14.8 · 0 | 17/17 (100%) · 360.0 · 6,772 | 17/17 (100%) · 176.5 · 6,293 | 17/17 (100%) · 147.4 · 6,773 |
| Task 7 | 7 | 0/7 (0%) · 2.5 · 0 | 5/7 (71%) · 31.9 · 0 | 7/7 (100%) · 150.8 · 3,236 | 7/7 (100%) · 92.2 · 3,236 | 7/7 (100%) · 67.5 · 3,078 |
| Task 8 | 14 | 1/14 (7%) · 1.9 · 0 | 12/14 (86%) · 13.9 · 0 | 14/14 (100%) · 388.1 · 7,132 | 14/14 (100%) · 176.6 · 6,581 | 14/14 (100%) · 125.6 · 6,653 |
| Task 9 | 7 | 0/7 (0%) · 2.3 · 0 | 3/7 (43%) · 39.2 · 0 | 7/7 (100%) · 331.6 · 5,716 | 7/7 (100%) · 132.3 · 4,326 | 7/7 (100%) · 101.1 · 4,326 |
| 5 cm | 59 | 6/59 (10%) · 2.0 · 0 | 54/59 (92%) · 14.4 · 0 | 59/59 (100%) · 331.5 · 6,052 | 55/59 (93%) · 154.0 · 5,477 | 57/59 (97%) · 120.2 · 5,621 |
| 10 cm | 49 | 3/49 (6%) · 1.9 · 0 | 24/49 (49%) · 36.7 · 0 | 47/49 (96%) · 322.2 · 5,476 | 45/49 (92%) · 148.2 · 4,758 | 45/49 (92%) · 111.2 · 4,903 |
| coordinated_layout | 39 | 7/39 (18%) · 1.9 · 0 | 27/39 (69%) · 14.6 · 0 | 38/39 (97%) · 327.3 · 5,908 | 38/39 (97%) · 164.9 · 5,765 | 38/39 (97%) · 115.5 · 5,669 |
| goal_only | 44 | 0/44 (0%) · 2.1 · 0 | 29/44 (66%) · 17.4 · 0 | 44/44 (100%) · 325.4 · 5,716 | 39/44 (89%) · 132.6 · 4,326 | 40/44 (91%) · 101.5 · 4,638 |
| object_only | 25 | 2/25 (8%) · 1.8 · 0 | 22/25 (88%) · 14.4 · 0 | 24/25 (96%) · 336.1 · 6,004 | 23/25 (92%) · 165.9 · 5,526 | 24/25 (96%) · 122.7 · 5,813 |


| Method | Successes |
| --- | ---: |
| Nominal VLA replay | 0/45 |
| Fresh OpenVLA-OFT | 5/45 |
| Phase-adaptive MPPI | 41/45 |
| Rule-based selective MPPI | 39/45 |
| Gemini Decision 1 | 39/45 |

The scored replay uses the same NominalReplay source as the 108-case campaign and the same reference digests as the three MPPI archives. All 4,408 executed actions are exact recorded prefixes. Against the frozen manifest, 40 live reset hashes agree exactly and five are validated by the pose check. Each replay reset is byte-identical to the associated original and readiness MPPI reset. Fresh OFT and Gemini match all 45 starting poses within the 1e-7 tolerance (largest component difference ≈2.36e-16 and 2.15e-11 respectively), with different live hashes. [Combined comparison][large_replay_comparison] · [Reset audit][large_replay_reset]

### Large shifts

| Group | Cases | Replay | Fresh OFT | Original | Readiness | Gemini |
| --- | --- | --- | --- | --- | --- | --- |
| Task 0 | 5 | 0/5 (0%) · 2.3 · 0 | 1/5 (20%) · 101.6 · 0 | 3/5 (60%) · 87.6 · 3,300 | 4/5 (80%) · 88.2 · 3,557 | 4/5 (80%) · 75.0 · 3,557 |
| Task 1 | 5 | 0/5 (0%) · 3.2 · 0 | 2/5 (40%) · 103.7 · 0 | 5/5 (100%) · 96.7 · 3,652 | 5/5 (100%) · 83.3 · 3,269 | 5/5 (100%) · 75.9 · 3,461 |
| Task 2 | 5 | 0/5 (0%) · 2.8 · 0 | 0/5 (0%) · 109.6 · 0 | 5/5 (100%) · 89.6 · 3,076 | 5/5 (100%) · 72.5 · 2,725 | 5/5 (100%) · 62.1 · 2,949 |
| Task 3 | 5 | 0/5 (0%) · 2.8 · 0 | 0/5 (0%) · 106.1 · 0 | 5/5 (100%) · 89.0 · 3,364 | 5/5 (100%) · 87.1 · 3,333 | 5/5 (100%) · 74.6 · 3,365 |
| Task 5 | 5 | 0/5 (0%) · 2.8 · 0 | 1/5 (20%) · 110.2 · 0 | 4/5 (80%) · 49.9 · 1,316 | 1/5 (20%) · 51.9 · 1,444 | 1/5 (20%) · 36.5 · 1,317 |
| Task 6 | 5 | 0/5 (0%) · 3.4 · 0 | 0/5 (0%) · 106.2 · 0 | 5/5 (100%) · 85.4 · 3,460 | 5/5 (100%) · 81.9 · 3,237 | 5/5 (100%) · 69.3 · 3,269 |
| Task 7 | 5 | 0/5 (0%) · 2.5 · 0 | 0/5 (0%) · 107.0 · 0 | 5/5 (100%) · 87.5 · 3,236 | 5/5 (100%) · 87.6 · 3,236 | 5/5 (100%) · 65.4 · 3,014 |
| Task 8 | 5 | 0/5 (0%) · 1.8 · 0 | 1/5 (20%) · 103.2 · 0 | 4/5 (80%) · 81.7 · 3,300 | 4/5 (80%) · 78.2 · 3,109 | 4/5 (80%) · 59.0 · 3,109 |
| Task 9 | 5 | 0/5 (0%) · 2.1 · 0 | 0/5 (0%) · 104.4 · 0 | 5/5 (100%) · 96.1 · 3,588 | 5/5 (100%) · 84.7 · 3,110 | 5/5 (100%) · 64.9 · 3,110 |
| 15 cm | 24 | 0/24 (0%) · 2.8 · 0 | 5/24 (21%) · 105.6 · 0 | 21/24 (88%) · 86.7 · 3,252 | 19/24 (79%) · 81.2 · 3,110 | 19/24 (79%) · 64.6 · 3,078 |
| 16 cm | 3 | 0/3 (0%) · 2.5 · 0 | 0/3 (0%) · 106.3 · 0 | 3/3 (100%) · 86.8 · 3,236 | 3/3 (100%) · 84.2 · 3,110 | 3/3 (100%) · 64.9 · 2,982 |
| 17 cm | 2 | 0/2 (0%) · 2.3 · 0 | 0/2 (0%) · 105.6 · 0 | 2/2 (100%) · 92.2 · 3,460 | 2/2 (100%) · 86.3 · 3,205 | 2/2 (100%) · 64.7 · 3,078 |
| 19 cm | 1 | 0/1 (0%) · 2.7 · 0 | 0/1 (0%) · 109.4 · 0 | 1/1 (100%) · 89.6 · 3,268 | 1/1 (100%) · 81.1 · 3,109 | 1/1 (100%) · 65.0 · 3,109 |
| 20 cm | 15 | 0/15 (0%) · 2.8 · 0 | 0/15 (0%) · 106.1 · 0 | 14/15 (93%) · 91.5 · 3,364 | 14/15 (93%) · 87.4 · 3,364 | 14/15 (93%) · 72.6 · 3,300 |
| coordinated_layout | 12 | 0/12 (0%) · 2.2 · 0 | 1/12 (8%) · 106.8 · 0 | 10/12 (83%) · 88.0 · 3,316 | 11/12 (92%) · 85.2 · 3,364 | 11/12 (92%) · 69.8 · 3,268 |
| goal_only | 28 | 0/28 (0%) · 2.8 · 0 | 2/28 (7%) · 106.5 · 0 | 28/28 (100%) · 89.6 · 3,284 | 25/28 (89%) · 83.8 · 3,142 | 25/28 (89%) · 65.2 · 3,094 |
| object_only | 5 | 0/5 (0%) · 3.2 · 0 | 2/5 (40%) · 101.4 · 0 | 3/5 (60%) · 83.8 · 3,332 | 3/5 (60%) · 81.1 · 3,237 | 3/5 (60%) · 67.4 · 3,142 |

The large cohort remains conditional on feasible, repeatable starts and usable references. Task 5 contributes both original failures on the small set and accounts for much of the selective loss in the large set. Fixture-associated Task 7 and Task 9 are represented by goal-only shifts. Equal sample size per task in the large set and uneven task/family weighting in the small set make the pooled success-rate change descriptive rather than a pure magnitude effect.

## 7. Architectural ablations on 45 hard 5–10 cm scenes

This cohort includes all 30 OFT failures and the 15 longest successful OFT trials in the published 108, chosen by executed action count. Every main ablation uses those scenes. Different reporting environments and reruns are identified below. The historical MPPI/evaluator logs include K48/H8 and K32/H5. All later architectural trials use K32/H5 unless explicitly stated.

| Variant | What was changed relative to its comparator | Scored outcome and provenance |
| --- | --- | --- |
| Historical original vs first full-space | Full-space enabled all six pose coordinates in sampled phases while using the same live FSM, VLA prior, height map, guards and cost formulation. | Historical original 44/45; first full-space 38/45. Fresh OFT 15/45 and replay 2/45 by selection. Mixed runtime/budget comparison. [Full-space archive][full] |
| Warm-start reduction vs first full-space | Both use K32/H5/8. Original MPPI samples phase-reduced coordinates and can shift the previous residual at a compatible cursor. | Warm 40/45 vs first full-space 38/45. Exact start on all 45. Separate WSL sessions. Warm archive finished 01–20, 21–40, 41–45. [Warm archive][warm] |
| Cold start vs warm start | Clear previous residual before planning. Live phase, aligned reference prior, action bounds, costs and per-phase settings are shared. | Cold GitHub checkpoint 33/40. Final 37/45 vs warm 40/45, all 45 exact resets, 34 shared successes. [Cold checkpoint][cold] · [Completed comparison](data/evaluation/libero-spatial-108-phase-ablation/cold-start/comparison.json) |
| Reference-free vs warm start | Use a live, mask-constrained geometric action prior and explicit guarded gripper commands; remove VLA input, timeline alignment and nominal-deviation cost. Warm residual, live phases and other costs still operate. | 0/45 vs warm 40/45, all 45 exact starts. Preserve 0/11 running snapshot and the later 0/25 paused checkpoint, then the completed 45. [Reference-free archive][no_ref] |
| Elapsed steps vs physical progress | Live FSM still chooses the segment. Cursor is segment start plus real steps since the occurrence's entry, bounded at the segment end. | 37/45 vs same-machine physical progress 40/45 (33 both, seven physical only, four elapsed only, one neither), all 45 exact. Exact McNemar p≈0.55. [PR 11][pr11] · [Elapsed archive][elapsed] |
| No height map / clearance vs warm | Skip map creation, refresh, clearance term and map-based candidate rejection, with clearance weight set to zero. | 43/45 vs warm 40/45, all 45 exact. 28/30 vs 25/30 in OFT failures and both 15/15 in long OFT successes. Exact McNemar p=0.25. Sude used one worker, warm used eight. [PR 12][pr12] · [Cost guide][costs] |
| No nominal-deviation cost vs warm | Set `nominal=0`. Keep the aligned VLA prior, its importance correction and all other terms. | 42/45 vs warm 40/45, all 45 exact. 27/30 vs 25/30 in OFT failures and both 15/15 in long OFT successes. Exact McNemar p=0.50. Same worker mismatch. [PR 12][pr12] · [Cost guide][costs] |
| Manual vs IOC-learned costs | Available runs use manually specified weights. | No empirical IOC comparison located. §16. |

The no-map ablation jointly removes a soft cost and a map-based rejection path. The reference-free ablation swaps the proposal, stopping/guard context and cost dependence together. Both outcome tables apply to the specific evaluated implementations. Sude's two rows have limited discordance, so the data allow success without these individual terms on this cohort and leave open their value in harder obstacle/contact scenarios.

## 8. Sampling-efficiency results

Yiğit's 360 scored trials use the same 45 hard cases at each K and both methods for each case, with H=5, eight workers, seed 0, camera-free execution and the same six-axis noise configuration file except for `samples`. Both methods run in the same process per (case, K) on macOS. When K is below eight, the active worker count for the batch is bounded by K. Configured order processes all budgets of a case before the next case. Each planning call reserves candidate 0 for the phase prior and candidate 1 for the warm proposal; the remaining K−2 are sampled. Real episode length, planning masks and terminated rollouts affect realized work.

| K | Full / adaptive successes | Median wall s, full / adaptive | Median ledger candidates, full / adaptive | Both / full-only / adaptive-only / neither | Exact McNemar p |
| ---: | ---: | ---: | ---: | --- | ---: |
| 4 | 41/45 / 40/45 | 46.95 / 42.95 | 632 / 516 | 37 / 4 / 3 / 1 | 1.000 |
| 8 | 38/45 / 43/45 | 52.83 / 49.49 | 1,116 / 924 | 36 / 2 / 7 / 0 | 0.180 |
| 16 | 40/45 / 39/45 | 59.76 / 54.53 | 2,116 / 1,732 | 35 / 5 / 4 / 1 | 1.000 |
| 32 | 40/45 / 40/45 | 70.67 / 65.73 | 3,908 / 3,268 | 37 / 3 / 3 / 2 | 1.000 |

The phase-adaptive method used fewer candidates and less wall time at each K in this sweep, including on exact-reset shared successes (§10). Native success did not increase monotonically with K. The K=32 adaptive rerun matched the archived warm results on 45/45 case outcomes. K=32 full-space reproduced 41/45 outcomes and increased from 38 to 40 successes; keep both results. The early K4/H3, K64/H12, original K48/H8, K32/H8 transport validation, K32/H5 reruns and K8/H5 selective probes are useful workload records and have different cohort/configuration histories. Task 7 tuning changed more than H. No fixed-K, independently varied H-only sweep was found. [PR 13][pr13] · [Sampling archive][sample]

## 9. Selective MPPI and Gemini Decision 1

### Rule-based development and checkpoints

The five-case list is Task 0 Init 0 nominal, Task 7 Init 0 goal X+5 cm, Task 0 Init 0 coordinated X+10 cm, Task 3 Init 0 object X+5 cm, and Task 5 Init 2 provisional object X+10 cm, all seed 0. Smoke v1 has one recorded runtime error and zero scored cases. Completed v2 used the original gate at K8/H5 and eight workers. Readiness used the same five scenes at K8/H5 and K32/H5, eight workers. The repeated third method in these ledgers is nominal replay (1/5 in each). The first gate scored 3/5 vs 4/5 original MPPI. Readiness scored 4/5 for both K values, tied with their paired original baseline. It restored the Task 7 result at K8 and both methods continued to fail Task 5. [Original selective guide][rule] · [Readiness guide][readiness]

The held-out protocol froze 20 small and eight large scenes outside the five development trials and excluded provisional Task 5. It ran serial matched pairs on one host, alternating method order, at K32/H5/8 with the same config and 320 cap. Original/readiness scored 19/20 vs 18/20 on small, 8/8 each on large and 27/28 vs 26/28 combined. MPPI-only candidates were 91,872 vs 85,088, with 35 isolated detector sequences for readiness. Real actions increased from 3,453 to 3,519. Across 26 shared successes, the median per-case reductions were 4.99% wall, 5.38% MPPI candidates, 5.34% total prediction sequences and 5.30% hypothetical control steps. The combined median wall was 154.99 vs 144.86 seconds across all episodes. The 28-case report includes phase and task breakdowns. [Holdout protocol][holdout] · [Local holdout report](outputs/benchmarks/selective-readiness-holdouts/report/analysis.json)

The small readiness archive went through 20/40/60/80/100/108 scored cases, with 92/100 captured in the 2 December UI snapshot and a verified final 100/108 at `f0fbd72`. All 108 reconstructed method videos are recorded as saved. Original/readiness has 100 shared successes, six original-only and two shared failures. Large original and selective each archived 15/30/45 rows and were completed at `14362e3` and `cbecf66`. They share exact resets, trajectory hashes and episode caps for all 45, with 38 shared successes, three original-only, one readiness-only and three both-failed. [Small readiness archive][small_select] · [Large readiness archive][large_select]

### Gemini development and final campaigns

Serdar's development set contains six scenes disjoint from the final 153. Small: Task 0 Init 1 object Y−5, Task 1 Init 1 coordinated X+10 and Task 2 Init 1 goal X−10 cm. Large: Task 0 coordinated X+15, Task 3 object X+15 and Task 7 goal Y+19 cm, all Init 0. Seed 0, one worker on both methods and K32/H5. Three large development cases had independent repeat-reset records. All five v6 pilots and their rule comparators scored 6/6 with zero API fallbacks. The thresholds 0.3/0.5/0.7 yielded identical decisions on these inputs because scores were ≤0.24 or ≥0.89. The fixed middle threshold 0.5 was chosen before the final campaigns. Seven extra development-only queries re-scored LIFT evidence after correcting the goal-band representation. The older text-generation experiments and the first Decision 1 freeze with three started final cases were superseded. Their full raw outputs are referenced in the guide in a separate local development directory and were not available in this checkout. [Frozen development record][gem_dev]

| Pilot | Selector | Evidence | Additional queries | Threshold | Succeeded | Wall Σ s | Wall mean s | Plan Σ s | MPPI candidates | MPPI hypothetical steps | Queries | API wait Σ s | Fallbacks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| compact | Gemini | compact/json | Entry only | 0.5 | 6/6 | 906.93 | 151.15 | 834.34 | 18496 | 92454 | 19 | 14.93 | 0 |
| compact | Rules | Readiness rules | — | — | 6/6 | 864.31 | 144.05 | 807.96 | 17920 | 89600 | 0 | 0.00 | 0 |
| phase-0.3 | Gemini | phase_specific/text | 8 + handoff | 0.3 | 6/6 | 900.60 | 150.10 | 828.57 | 18496 | 92454 | 20 | 15.67 | 0 |
| phase-0.3 | Rules | Readiness rules | — | — | 6/6 | 858.30 | 143.05 | 803.17 | 17920 | 89600 | 0 | 0.00 | 0 |
| phase-0.5 | Gemini | phase_specific/text | 8 + handoff | 0.5 | 6/6 | 1,014.12 | 169.02 | 850.15 | 18496 | 92454 | 20 | 104.45 | 0 |
| phase-0.5 | Rules | Readiness rules | — | — | 6/6 | 883.75 | 147.29 | 826.01 | 17920 | 89600 | 0 | 0.00 | 0 |
| phase-0.7 | Gemini | phase_specific/text | 8 + handoff | 0.7 | 6/6 | 896.73 | 149.45 | 828.41 | 18496 | 92454 | 20 | 11.00 | 0 |
| phase-0.7 | Rules | Readiness rules | — | — | 6/6 | 850.95 | 141.82 | 795.04 | 17920 | 89600 | 0 | 0.00 | 0 |
| phase-entry | Gemini | phase_specific/text | Entry only | 0.5 | 6/6 | 896.84 | 149.47 | 824.64 | 18496 | 92454 | 19 | 16.23 | 0 |
| phase-entry | Rules | Readiness rules | — | — | 6/6 | 856.58 | 142.76 | 801.38 | 17920 | 89600 | 0 | 0.00 | 0 |

The archived pilot metrics contain total wall and planning times and total workload. The distributions and per-episode real step counts are unavailable in the published pilot summary. The recorded selectors share a fixed task context and a question about whether guarded replay will finish the current objective. Compact JSON and phase-specific text differ in representation and measurement set; the query-policy comparison introduces periodic and handoff questions. Timing variation across otherwise identical threshold decisions includes large variation in API latency.

Final Gemini: 102/108 vs rule 100/108 small and 39/45 vs rule 39/45 large, with **141/153 vs 139/153** pooled. Both improved cases are in the small set. The combined archive flags **153 pose-tolerance matches, zero exact live reset hashes and zero unmatched pairs**. Manifest and recorded-reference hashes matched across all 153. Small-to-large pooling is a count of the two registered cohorts. It retains their different budgets and case designs. The historical rule episodes originated from a different runtime, so Gemini wall times are descriptive. [Combined comparison][gem_all] · [Gemini archive][gem]

| Cohort | Selector | Succeeded | Activated / eligible | MPPI candidates | MPPI hypothetical steps | API queries | API wait Σ s | Fallbacks | Wall Σ s | Plan Σ s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 108 | Gemini | 102/108 | 436/522 | 554208 | 4174245 | 394 | 240.31 | 0 | 11,798.20 | 10,199.62 |
| 108 | Rules | 100/108 | 447/520 | 531344 | 3999368 | 0 | 0.00 | 0 | 15,412.51 | 13,514.98 |
| 45 large | Gemini | 39/45 | 169/212 | 135775 | 678237 | 163 | 100.61 | 0 | 2,955.64 | 2,303.52 |
| 45 large | Rules | 39/45 | 177/212 | 136192 | 680226 | 0 | 0.00 | 0 | 3,599.01 | 2,873.26 |
| Combined | Gemini | 141/153 | 605/734 | 689983 | 4852482 | 557 | 340.93 | 0 | 14,753.84 | 12,503.14 |
| Combined | Rules | 139/153 | 624/732 | 667536 | 4679594 | 0 | 0.00 | 0 | 19,011.51 | 16,388.25 |

Gemini activated in fewer eligible phase occurrences overall, and it used more MPPI candidates across the combined cohort. The decline in activations and rise in candidates are compatible because candidate counts also depend on how many steps remain after an activation and which budget a case uses. The evidence shows equal large-shift outcomes and two more small-shift successes than rules. It does not establish an overall latency or computation advantage.

### Activation and failure by manipulation phase

Eligible counts below are phase occurrences, sometimes more than one in an episode. Delayed means activation after phase entry. Terminal failures follow the episode ledger. Detailed holdout phase comparisons and per-phase wall/candidate reductions are in `outputs/benchmarks/selective-readiness-holdouts/report/phases.csv`.

| Method / cohort | Phase | Eligible | Activated | Delayed | Replay steps | MPPI steps | MPPI candidates | Phase wall Σ s | Terminal failures in phase |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 108 readiness | MOVE_ABOVE | 108 | 101 | 26 | 469 | 1148 | 50,016 | 3,305.22 | 0 |
| 108 readiness | APPROACH | 108 | 108 | 3 | 3 | 5520 | 250,192 | 5,885.94 | 0 |
| 108 readiness | LIFT | 102 | 36 | 21 | 275 | 378 | 17,168 | 489.04 | 1 |
| 108 readiness | TRANSPORT | 101 | 101 | 14 | 151 | 2278 | 100,352 | 2,502.97 | 0 |
| 108 readiness | PLACE | 101 | 101 | 2 | 18 | 2561 | 113,616 | 2,858.45 | 0 |
| 108 readiness | RECOVER | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | 5 |
| 45 large readiness | MOVE_ABOVE | 45 | 38 | 14 | 286 | 359 | 11,488 | 909.81 | 0 |
| 45 large readiness | APPROACH | 45 | 45 | 4 | 4 | 1828 | 58,496 | 1,232.79 | 0 |
| 45 large readiness | LIFT | 43 | 15 | 6 | 117 | 153 | 4,896 | 108.29 | 3 |
| 45 large readiness | TRANSPORT | 40 | 40 | 0 | 0 | 882 | 28,224 | 553.37 | 0 |
| 45 large readiness | PLACE | 39 | 39 | 0 | 0 | 1034 | 33,088 | 651.00 | 0 |
| 45 large readiness | RECOVER | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | 2 |
| 108 Gemini | MOVE_ABOVE | 108 | 100 | 3 | 231 | 1248 | 53,968 | 2,168.33 | 0 |
| 108 Gemini | APPROACH | 108 | 108 | 3 | 6 | 5628 | 255,632 | 4,624.23 | 0 |
| 108 Gemini | LIFT | 102 | 26 | 21 | 374 | 483 | 23,184 | 527.56 | 0 |
| 108 Gemini | TRANSPORT | 102 | 100 | 2 | 45 | 2458 | 107,824 | 2,082.73 | 0 |
| 108 Gemini | PLACE | 102 | 102 | 0 | 0 | 2566 | 113,600 | 2,131.23 | 0 |
| 108 Gemini | RECOVER | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | 5 |
| 45 large Gemini | MOVE_ABOVE | 45 | 39 | 1 | 150 | 480 | 15,360 | 731.39 | 0 |
| 45 large Gemini | APPROACH | 45 | 45 | 4 | 4 | 1793 | 57,376 | 969.36 | 0 |
| 45 large Gemini | LIFT | 43 | 7 | 6 | 186 | 86 | 2,751 | 95.06 | 3 |
| 45 large Gemini | TRANSPORT | 40 | 39 | 0 | 12 | 863 | 27,616 | 477.80 | 0 |
| 45 large Gemini | PLACE | 39 | 39 | 0 | 0 | 1021 | 32,672 | 549.52 | 0 |
| 45 large Gemini | RECOVER | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | 2 |
| Small holdout readiness | MOVE_ABOVE | 20 | 19 | 6 | 91 | 194 | 6,208 | 884.16 | 0 |
| Small holdout readiness | APPROACH | 20 | 20 | 1 | 1 | 859 | 27,488 | 977.03 | 0 |
| Small holdout readiness | LIFT | 20 | 4 | 3 | 66 | 34 | 1,088 | 43.72 | 1 |
| Small holdout readiness | TRANSPORT | 19 | 18 | 2 | 30 | 343 | 10,976 | 379.61 | 0 |
| Small holdout readiness | PLACE | 19 | 19 | 1 | 9 | 424 | 13,568 | 467.01 | 0 |
| Large holdout readiness | MOVE_ABOVE | 8 | 7 | 3 | 57 | 46 | 1,472 | 285.05 | 0 |
| Large holdout readiness | APPROACH | 8 | 8 | 1 | 1 | 328 | 10,496 | 404.85 | 0 |
| Large holdout readiness | LIFT | 8 | 2 | 1 | 23 | 42 | 1,344 | 50.02 | 0 |
| Large holdout readiness | TRANSPORT | 8 | 8 | 0 | 0 | 192 | 6,144 | 213.79 | 0 |
| Large holdout readiness | PLACE | 8 | 8 | 0 | 0 | 197 | 6,304 | 219.62 | 0 |

## 10. Computational efficiency and exact-reset comparisons

The interim report recorded a 329.00 s median episode wall time and 92.4% of aggregate episode wall spent in planning for the historical small-shift MPPI campaign on an Intel Core i9-14900HX. The ledger identifies three four-worker cases alongside the standard eight-worker runs. The old small OFT path ran in Colab with GPU inference; the later large OFT import used a Colab L4. An OFT policy call produces an action chunk, whereas MPPI may score a new batch on each active step. Candidate counts count new sequences and ledger hypothetical steps count environment control actions inside those predictions, not low-level physics integration substeps.

The table joins by task, initial-state index, seed and variant. “Exact reset” means byte-for-byte equal live reset hashes. “Same ref SHA” counts a shared populated trajectory digest. Fresh inference and reference-free experiments have no paired trajectory digest by design. The outcomes cover all joined cases. Timing uses **only exact-reset shared successes** and reports both medians plus the median of `100 × (left − right) / left` per case. Timing still reflects host, code and resource differences described in §14.

| Baseline → variant | Case pairs | Exact reset | Same manifest hash | Same ref SHA | Same cap | Both / left-only / right-only / neither | Exact both success | Exact shared success median wall s left / right | Median paired time reduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 108 · replay → fresh OFT | 108 | 0 | 108 | 0 | 108 | 8 / 1 / 70 / 29 | 0 | — | — |
| 108 · fresh OFT → original | 108 | 0 | 108 | 0 | 108 | 77 / 1 / 29 / 1 | 0 | — | — |
| 108 · original → readiness | 108 | 104 | 108 | 108 | 108 | 100 / 6 / 0 / 2 | 98 | 331.55 / 157.60 | +51.0% |
| 108 · readiness → Gemini | 108 | 0 | 108 | 108 | 108 | 100 / 0 / 2 / 6 | 0 | — | — |
| 45 large · fresh OFT → original | 45 | 0 | 45 | 0 | 45 | 4 / 1 / 37 / 3 | 0 | — | — |
| 45 large · original → readiness | 45 | 45 | 45 | 45 | 45 | 38 / 3 / 1 / 3 | 38 | 89.61 / 84.45 | +6.5% |
| 45 large · readiness → Gemini | 45 | 0 | 45 | 45 | 45 | 39 / 0 / 0 / 6 | 0 | — | — |
| 45 hard · historical original → full-space | 45 | 43 | 45 | 45 | 45 | 38 / 6 / 0 / 1 | 36 | 308.30 / 183.59 | +40.2% |
| 45 hard · full-space → warm rerun | 45 | 45 | 45 | 45 | 45 | 34 / 4 / 6 / 1 | 34 | 184.29 / 149.11 | +17.0% |
| 45 hard · warm → cold | 45 | 45 | 45 | 45 | 45 | 34 / 6 / 3 / 2 | 34 | 153.63 / 152.98 | +0.2% |
| 45 hard · warm → reference-free | 45 | 45 | 45 | 0 | 45 | 0 / 40 / 0 / 5 | 0 | — | — |
| 45 hard · warm → no height map | 45 | 45 | 45 | 45 | 45 | 40 / 0 / 3 / 2 | 40 | 153.36 / 310.32 | -103.7% |
| 45 hard · warm → no nominal cost | 45 | 45 | 45 | 45 | 45 | 40 / 0 / 2 / 3 | 40 | 153.36 / 334.36 | -113.9% |
| 45 hard · physical → elapsed | 45 | 45 | 45 | 45 | 45 | 33 / 7 / 4 / 1 | 33 | 66.43 / 76.56 | -19.1% |
| 45 hard · K=4 full → adaptive | 45 | 45 | 45 | 45 | 45 | 37 / 4 / 3 / 1 | 37 | 46.95 / 43.08 | +7.9% |
| 45 hard · K=8 full → adaptive | 45 | 45 | 45 | 45 | 45 | 36 / 2 / 7 / 0 | 36 | 53.42 / 49.83 | +6.4% |
| 45 hard · K=16 full → adaptive | 45 | 45 | 45 | 45 | 45 | 35 / 5 / 4 / 1 | 35 | 59.88 / 55.33 | +8.3% |
| 45 hard · K=32 full → adaptive | 45 | 45 | 45 | 45 | 45 | 37 / 3 / 3 / 2 | 37 | 71.04 / 65.93 | +7.5% |
| Small holdout · original → readiness | 20 | 20 | 20 | 20 | 20 | 18 / 1 / 0 / 1 | 18 | 154.99 / 142.12 | +5.0% |
| Large holdout · original → readiness | 8 | 8 | 8 | 8 | 8 | 8 / 0 / 0 / 0 | 8 | 162.50 / 150.74 | +5.7% |

The strongest small-scale runtime comparisons are the order-alternated holdouts, the matched large 45 original/readiness protocol, and the paired elapsed and budget runs. For the 38 shared large-shift successes, median wall fell from 89.61 to 84.45 s and the median per-case reduction was 6.5%. Small 108 historical comparisons have larger wall differences even within the exact-reset subset, but compute conditions and code changed between runs. Ablated Sude timings have an explicit one-versus-eight worker discrepancy.

The new large-shift nominal replay matched original and readiness MPPI on 45/45 exact live reset hashes and all three reference-based controllers on 45/45 recording digests. Each historical method had zero shared successes with replay, so no shared-success runtime comparison exists. [Five-method reset audit][large_replay_reset]

### Single-case rollout engineering tests

Emir tested Task 0 Init 0 coordinated X+10 cm with K32/H5 and eight workers. The logged variants have the same reset and terminal state hashes, 118 real actions, 3,172 counted candidates and 15,852 simulated control steps. These are single-case timings.

| Saved variant | Wall s | Planning s | Evidence |
| --- | ---: | ---: | --- |
| Stock native path | 171.42 | 147.42 | `outputs/mppi/forward-reuse-20261123-153227/stock/ledger.jsonl` |
| Reuse measurement | 161.21 | 140.70 | `outputs/mppi/forward-reuse-20261123-153227/reuse/ledger.jsonl` |
| Reuse active | 151.92 | 126.95 | `outputs/mppi/forward-reuse-20261123-153227/reuse-active/ledger.jsonl` |
| Both opt-in caches, initial timing | 138.11 | 118.77 | `outputs/mppi/opt-in-caches-20261123-160524/both/ledger.jsonl` |
| Both opt-in caches, verified timing | 151.40 | 130.20 | `outputs/mppi/opt-in-caches-verified-20261123-161222/both/ledger.jsonl` |

The reverse-order Task 0 Y+5 cm comparator pilot changed the full versus reduced timing ordering, with identical per-method work counts. Both runs are in Appendix C. Treat the single-case cache and method-order results as engineering checks. The controlled K-grid has four complete budgets and supports a more stable comparison.

## 11. Methodology through the interim report

The frozen policy takes the language instruction, two cameras and robot proprioception. The nominal recording connects the pre-action state, normalized action, post-action simulator state and native success. Offline annotation runs the same FSM advancement logic over recorded observations with a policy for admitting reference segments. The live observer supplies current EE pose, bowl/plate/support geometry, gripper, intended contacts, grasp co-motion and possession. The controller updates `MOVE_ABOVE → APPROACH → GRASP → LIFT → TRANSPORT → PLACE → RELEASE` with retreat/recovery and terminal states. Handoffs are physical, using lateral and height bands, clearance, gripper and evidence of possession. Targets are rebuilt in live coordinates. Examples include a grasp pose relative to the bowl and a placement pose using the live plate and held transform.

Reference alignment chooses a half-open recorded segment for the live phase. Physical progress maps onto a stored phase-specific profile and advances a bounded monotone cursor. Gripper-event indexing and guarded continuation handle contact/grasp and segment tails. Masks apply to the correction in named controller coordinates. The interim motion masks primarily use XY in MOVE_ABOVE and TRANSPORT, Z in LIFT, XYZ in APPROACH and PLACE, and guarded gripper commands in GRASP and RELEASE. A descent guard may further restrict Z while centering. Recorded rotations remain available even where their corrections are masked off.

A 2.5D height map rasterizes the tabletop and transformed object geometry at 5 mm. Layer identities and occupancy/unsupported information let footprint queries distinguish the plate, the bowl, its source support and forbidden obstacles. Clearance looks at footprint points for the gripper and carried object, with intended-contact rules and phase margins. An approximate term per footprint point is the square of `max(0, sampled_top + margin − point_z)` with phase-dependent aggregation. Single top heights have known failures around sides, thin rims and overhangs. A map-marked exact-check requirement rejects candidates unless the rollout supplies corresponding evidence.

The core forms a bounded phase prior `U` from the aligned actions, possibly shaped toward a live target. A valid previous correction can provide the warm center `C`. The candidate array contains deterministic anchors at `U` and `C` and bounded Gaussian samples around `C` on the active coordinates. All MuJoCo candidate trajectories start from the same private restored live snapshot, including controller and RNG state. After each action the private worker returns the predicted state summaries; parallel worker results are fused in candidate order.

For candidate `k`, the score combines goal, clearance, smoothness, and deviation plus a sampling correction. Goal is squared normalized terminal target error on the phase axes, with mean lateral error added in APPROACH and PLACE. Smoothness is the mean squared normalized action difference from the previous action and between successive candidates. Nominal deviation penalizes the mean squared normalized action difference from `U`. Normalization uses the half-action-range in each cost coordinate. The sampling correction is `λ Σ[(C−U)(Aₖ−C)/σ²]` over active dimensions and horizon, following the bounded implementation's approximation. Finite scores receive `pₖ ∝ exp(−(scoreₖ − min(score))/λ)`. The optimizer averages the candidate corrections, clamps the updated plan and executes the first action. The live simulator observes the consequence before replanning. Isolation failure, an exhausted unpermitted reference and absence of finite candidates have explicit diagnostics. [Interim report][interim] · [Core source][core] · [Cost source][cost_code]

| Config family | K/H | Manual goal / clearance / smoothness / nominal | Important details |
| --- | --- | --- | --- |
| Historical standard, remaining and tuned Task 7 | 48/8 or 32/5 | 5 / 1 / 0.01 / 0.01 | Goal and clearance scales 0.05 m and 0.01 m. Default temperature 1 and translation noise σ=0.25 per axis. MOVE_ABOVE 0.5, σ=(0.40,0.40,0.25), XY goal; LIFT 0.5, σ=(0.25,0.25,0.40), Z goal; PLACE 0.6, σ=(0.35,0.35,0.20); APPROACH σ=(0.10,0.10,0.25); TRANSPORT XY goal. The tuned Task 7 config disables the live XY transport prior and explicitly authorizes reference holds in five motion phases. |
| Full-space and 45-hard reruns / budget study | 4, 8, 16 or 32 / 5 | 5 / 1 / 0.01 / 0.01 | Six pose-noise components at base σ=0.25; phase translation/temperature overrides follow the same settings. Full-space enables rotation perturbations. Reduced sampling still uses phase masks. |
| Cost and reference ablations | 32/5 | No-map 5 / 0 / 0.01 / 0.01; no nominal cost or reference-free 5 / 1 / 0.01 / 0 | Ref-free replaces the prior as well. See §12. |
| Recorded diagnostic / initial tuning | Typically 64/12; other local development values in Appendix C | Consult the stored run/config files | Early diagnostic `configs/mppi/core.json` and native local experiment configurations have their own provenance. |
| Both selective approaches | Per-case archived optimizer configuration; fixed K32/H5 in large/holdouts | Same as associated planner | Gate and model settings are loaded separately. |

## 12. Technical developments after the interim report

### Selective planning and nominal prediction

The selector adds a separate phase-occurrence state upstream of MPPI. In MOVE_ABOVE, APPROACH, LIFT, TRANSPORT and PLACE, while the FSM permits sampling and there is an active perturbation axis, the method can follow the phase-aligned reference with gripper/descent guards. Every real observation advances the FSM and checks the same phase occurrence. A clear adaptation decision changes `REFERENCE_ONLY` to `MPPI_ACTIVE` and clears stale warm state. MPPI stays latched until the FSM exits that occurrence. GRASP, RELEASE, RETREAT and recovery retain their guarded controller paths. For replay, the routine checks any upcoming descent against live lateral error and clips the preview at an unsafe change. Reference exhaustion invokes existing planner continuation when permitted.

Geometry thresholds in both gate configs include 3.5 cm target displacement, 0.30 rad target rotation, 1.8 cm support-height change, 2.5 cm held-object shift and 6 cm reference deviation. Objects moving over 2 cm in a 13 cm preview neighborhood can ask for a probe. The 16-action progress window uses 5 mm for MOVE_ABOVE/TRANSPORT, 4 mm for APPROACH/PLACE and 3 mm for LIFT. Three consecutive observations can confirm unexpected penetrating contact or predicted loss of bilateral finger contact; the penetration threshold is 1 mm. An isolated nominal preview spans up to five aligned actions and compares goal improvement, terminal status, footprint clearance, contacts and possession. The forecast treats excess clearance violation above 12 mm, out-of-bounds/exact-check requirements, unexpected contact and confirmed predicted loss as evidence for intervention. For insufficient progress, the required improvement is bounded by the phase tolerance, half the expected reference improvement and half the error outside the goal band, with a 1 mm floor for the progress trigger. The initial configuration probes on entry and periodically every 16 actions with at least eight actions between probes. A probe may replace candidate zero only when the guarded preview equals the optimizer's entire effective prior at the same live state. [Gate][gate] · [Original selective guide][rule]

### Transition readiness and the selective Task 7 fix

Initial Task 7 selective MPPI replayed the first three MOVE_ABOVE actions and entered APPROACH at 120.6 mm of lateral grasp error, versus 44.1 mm after 13 actions for original MPPI. The archived preview showed 8.4 mm improvement against a 4.3 mm minimum yet still ended 118.7 mm from alignment. The probe's progress test allowed a poor handoff. Early replays used indices 0, 0 and 1 as the live cursor advanced. Both methods later reached GRASP with similar poses and achieved bilateral contact. The failed grasp verification had 8.05 mm relative handled-bowl drift against a 6.40 mm measured limit, establishing the proximate stop. Earlier handoff, different recovery/approach actions and a different noise history are coupled in this trace. This episode differs from all seven old benchmark Task 7 LIFT stalls.

Readiness projects the archived EE displacement over the current live pose. MOVE_ABOVE and TRANSPORT flag a descent greater than 1.5 mm ending outside 1.5× the relevant lateral handoff band. APPROACH checks a crossing of live XY/Z grasp bands with a 0.75× lateral threshold. Orientation mismatch above 0.30 rad and finger deviation above 4 mm are logged diagnostics. LIFT checks loss of clearance and possession while approaching its 20 mm near-target band. PLACE checks projected support penetration beyond 5 mm or lateral error above 0.75× the release band as the 15 mm support-height region is entered. Approximate held-body projection assumes a stable transform. The dedicated readiness probe runs near a boundary or when ≤5 reference actions remain, at most once per occurrence and respecting the eight-action min spacing. The default suppresses blanket entry and periodic probes but retains risk-triggered previews.

Readiness triggered at action zero on that Task 7 case, because a descent of 3.30 mm projected 118.6 mm of lateral error against its 67.5 mm readiness limit. The K8 rerun matched the baseline's 151 actions, phase labels, poses and 892 counted sequences. This verifies the repaired behavior on the development reset. The independent 28-case holdout measures broader behavior. [Readiness source][transition] · [Readiness guide][readiness]

### Full-space, warm/cold, reference-free and elapsed alignment

- **Full-space.** Ata's implementation selects the full-space action mask for eligible phases, samples XYZ and three rotations with six-axis noise and retains the live FSM and phase target/cost. Guarded gripper and safety paths are still driven by the phase. The original action prior and guarded continuation remain part of this comparator. This isolates the sampling coordinates more closely in the fixed-budget and same-process comparisons. [Full-space archive][full] · [MPPI driver][driver]
- **Warm and cold starts.** Warm reuse requires the same phase, half-open segment, active and prior masks, centering state, a consecutive real action and matching next cursor. The previous chosen residual is shifted one row with zero tail. Cold-start's driver explicitly clears `_residual`, `_warm_key` and `_next_cursor` before each planning call and errors if the report indicates reuse. The deterministic prior anchor remains, so cold and warm both have VLA knowledge. Local code is `scripts/evaluate_phase_ablation_case.py`. The complete result and first 40 archived cases remain independently checkable.
- **Reference-free.** `LivePlanningFSM` requests live planning and provides reduced masks without alignment. `live_motion_prior` begins from zero arm movement and phase-correct open/close. Where centering, placing or using the live transport prior, it maps `(target − EE)/H` into feasible normalized horizontal offsets. Descent is clipped while centering. The driver uses live bowl points and live geometry, has no recorded provisional pickup shortcut, and uses current context for warm reuse. For this variant the nominal weight is zero and there is no recorded VLA action or orientation trajectory. The ablation failed 38 times in RECOVER with stalls and seven in GRASP with `live_gripper_guard`. Implementation is in local `scripts/reference_free_mppi.py`; archived runs preserve source digests and diagnostics. [Reference-free archive][no_ref]
- **Elapsed steps.** `elapsed_steps` is a reference-index policy inside the normal live FSM/aligner stack. It saves entry index `t₀` for an occurrence, chooses `cursor = min(stop, start + t − t₀)` with monotone continuation, and uses the same segment boundaries and guarded reference hold. Physical progress estimates state-dependent distance, maps progress to the stored profile and bounds forward jumps. The elapsed cursor averaged 2.5 actions ahead (median one). About 40% of real control steps ran into padding or hold, with the strongest reported overrun in PLACE (59%) and APPROACH (46%). [Elapsed implementation][align] · [Elapsed results][elapsed]

### Cost ablations and the height-map path

The no-heightmap class uses `use_height_map=False` and requires zero clearance weight. The evaluator skips both build and refresh; `trajectory_costs` accepts `height_map=None` in this zero-weight path, produces zero clearance features and skips map-specific rejection. No-nominal-cost requires zero weight for the nominal-distance term and preserves the live phase-aligned VLA sampling prior, smoothness and importance correction. Each config differs from the six-axis K32/H5 file by one cost weight. The archive contains trace-derived EE/bowl path diagnostics as well as task, phase, workload and cohort summaries. [PR 12][pr12] · [Implementation][driver] · [Cost guide][costs]

The basic 5 mm map, exact comparison refresh for moved geometry and the validation of 436 settled scenes predate the interim. Subsequent runtime work avoids routine map refresh during aligned replay and on qualifying zero-mask GRASP/RELEASE/RETREAT actions; risky previews and sampled actions still request it. The opt-in static table cache on `rollout-forward-reuse` keys a table raster on the exact geometry and grid and continues to rasterize dynamic layers, including changed objects and overhangs. Reusing the table helps amortize rebuilds without changing the dynamic semantics. The no-map ablation and timing study evaluate different effects. [Readiness guide][readiness] · [Rollout branch][reuse_branch]

### Native rollout and evaluation efficiency

Each candidate worker has its own simulator, opened camera-free where configured, and restores an observation from a complete snapshot. The branch optimization reuses the already-valid MuJoCo forward pass just before the single-arm OSC controller refresh on the supported simulator path. It is limited to private compatible steps and preserves stock behavior on other runtime/controller paths. Optional snapshot decoding caches packed-array decoding once per camera-free worker batch while handing each candidate an independent writable copy. Worker restore/step sums overlap across processes, so comparing them as cumulative wall time overstates elapsed time. The session can record candidate time, batch wall, detector costs, planning, FSM and map separately. [Rollout branch][reuse_branch] · [Matched timing guide][holdout]

Large-shift and selective campaigns freeze selections, preserve the variant and controller digest, retain method labels, trace metadata and per-case start state checks, and promote completed attempts into checksum-verified batches. Stale/interrupted attempts are kept separately for audit. Scored trials can run without RGB; a video is replay-rendered from executed commands and published after initial/final trace checks. The inspector can resume saved campaigns and display trace and video outcomes by method, task, shift and phase. The separate OFT notebook and import preserve Colab run metadata and original ZIP/file checksums. [Large manifest][frozen_large] · [Benchmark workflow][workflow] · [Inspector guide][inspector]

### Gemini Decision 1

The adapter sends a fixed task context, a binary question about immediate corrective planning and a typed reason question through Google's Decisions API using model `gemini-decision-1`. It returns a score interpreted as the yes probability and one of six reasons (replay on track, replay misses target, stalled progress, changed scene, unsafe contact/clearance, or misaligned handoff). Query results carry the score, reason/probability, phase tick, measured features, attempts, latency, token counts and fallback evidence. The selector outputs an MPPI activation decision. Joint or Cartesian actions still come from guarded replay or MPPI.

Phase-specific text is constructed from live and recorded evidence. It gives current geometric error, forecast replay-end error and margin, progress, upcoming handoff and relevant geometry. LIFT reports predicted remaining shortfall for clearing support and the mandatory rule for exhausted reference. The previous zero-band representation exaggerated small lift shortfalls. The fixed policy asks at entry, every eight replay actions and near handoff, and latches MPPI when the score is at least 0.5. Hard guards retain precedence for blocked descent, reference exhaustion, repeated unexpected contact and vetoes from physical forecasts. Between API calls selected rule evidence can trigger a short physical preview. Transient errors retry up to three attempts with an eight-second configured timeout; after an error the readiness detector governs that occurrence and the selector can retry after four control steps. Final output used the checksum-frozen selector and archived rule cohort, with 557 API queries, about 340.93 s total API latency and zero fallbacks. [Gemini implementation][gem_code] · [Frozen selector][gem_freeze]

### Inverse optimal control

The published configs, branch/PR histories and accessible experiment data did not yield an IOC training method, feature dataset, optimizer, learned weight snapshot or scored comparison. §11 gives the manually configured weights and §7 gives nearby evaluated cost ablations. Those records do not establish learned weights. No attribution is assigned for IOC without corroboration.

## 13. Findings and failure analysis

- **Spatial adaptation.** The native OFT baseline succeeded on 28/30 unmodified recording attempts, 78/108 small shifted cases and 5/45 large shifted cases. These datasets have different case pools and execution settings. Original MPPI succeeded on 106/108 and 41/45 under their recorded settings. Within the small-shift cohort the paired outcome advantage is large even though the fresh and local live byte hashes differ. In the large cohort, fresh OFT had 0/15 successes at exactly 20 cm and original MPPI had 14/15. The early open-loop replay run gives 2/161 for goal-only shifts; the same recorded actions seldom land on a relocated plate.
- **Reduced action space and warm start.** At the same K/H, reduced sampling uses fewer candidates over the complete fixed-budget episodes. Success differences vary by K and are small in the paired tests. Warm versus cold shows a three-case net advantage with 34 shared successes. The single-case reversed-order timing and the later K32 full-space rerun help separate method effects from host/session or revision effects.
- **Reference and alignment.** The live-prior-only reference-free controller failed all 45, primarily after loss/failed confirmation of possession. Rotation and grasp behavior available from the stored VLA sequence can matter, but the combined ablation does not isolate a specific channel. Elapsed-step indexing overran grasp/placement timing more often and had a longer median episode (148 vs 124 real actions). Preserving the VLA prior while removing only its explicit deviation term was compatible with success on 42/45.
- **Clearance and geometrical coverage.** The map tests establish predictable raster and refresh behavior. The no-map ablation removed both clearance scoring and map rejection and still succeeded on 43/45. On these cases the ablation does not demonstrate a reliability advantage for the map. The tested cohort provides limited evidence about undercuts and obstacle diversity. Task 4's drawer profile is unsupported. Its support lies beneath overhead geometry that cannot be represented by a single column top.
- **Selective failure chains and Gemini.** The Task 0 object Y−5 cm holdout divergence began with replay during LIFT. At selective RELEASE the bowl bottom was 6.48 mm below plate support; the release guard withheld the extra open action, whereas the original trial was 0.91 mm above support and completed. The final penetration also depends on different transport/actions before RELEASE. Task 3 coordinated Y−10 cm stalled for both in the holdout. Final Gemini rescued the small Task 0 object Y−5 cm RELEASE case and Task 3 goal X−5 cm LIFT case from the readiness archive. Both selectors still failed the same six Task 5 small cases and same six large cases overall. On large shifts both selectors rescued Task 0 coordinated X−20 cm versus original, but lost three Task 5 goal-only leads during LIFT. [Holdout analysis][holdout] · [Gemini outcomes][gem_all]
- **Nominal annotation edge cases.** Sude's manual review documented native grasp flags failing to corroborate video-visible grasps (Task 3 Init 2 and Task 6 Init 1). Tilt caused apparent loss during continued possession in Task 7 Init 0 and Task 5 examples. Task 5 Init 1 subsequently had a real drop around states 156–157. These are observation/guard findings, distinct from benchmark failure counts. [Annotation review][annotation]

| Method/cohort | Task | Init | Variant | Failure phase | Reason | Steps |
| --- | --- | --- | --- | --- | --- | --- |
| 108 original | 5 | 2 | coordinated_layout/x-0.10 | RECOVER | phase_stalled | 89 |
| 108 original | 5 | 2 | object_only/x+0.10 | GRASP | reference_horizon_exhausted | 74 |
| 108 readiness | 0 | 0 | object_only/y-0.05 | RELEASE | reference_horizon_exhausted | 116 |
| 108 readiness | 3 | 0 | goal_only/x-0.05 | LIFT | phase_stalled | 117 |
| 108 readiness | 5 | 2 | coordinated_layout/x-0.10 | RECOVER | phase_stalled | 89 |
| 108 readiness | 5 | 2 | goal_only/x+0.05 | RECOVER | phase_stalled | 96 |
| 108 readiness | 5 | 2 | goal_only/x-0.10 | RECOVER | phase_stalled | 96 |
| 108 readiness | 5 | 2 | goal_only/y+0.10 | RECOVER | phase_stalled | 96 |
| 108 readiness | 5 | 2 | goal_only/y-0.05 | RECOVER | phase_stalled | 96 |
| 108 readiness | 5 | 2 | object_only/x+0.10 | GRASP | reference_horizon_exhausted | 74 |
| 108 Gemini | 5 | 2 | coordinated_layout/x-0.10 | RECOVER | phase_stalled | 89 |
| 108 Gemini | 5 | 2 | goal_only/x+0.05 | RECOVER | phase_stalled | 96 |
| 108 Gemini | 5 | 2 | goal_only/x-0.10 | RECOVER | phase_stalled | 96 |
| 108 Gemini | 5 | 2 | goal_only/y+0.10 | RECOVER | phase_stalled | 96 |
| 108 Gemini | 5 | 2 | goal_only/y-0.05 | RECOVER | phase_stalled | 96 |
| 108 Gemini | 5 | 2 | object_only/x+0.10 | GRASP | reference_horizon_exhausted | 74 |
| 45 large original | 0 | 0 | coordinated_layout/x-0.15 | RECOVER | possession_lost | 82 |
| 45 large original | 0 | 0 | coordinated_layout/x-0.20 | RELEASE | reference_horizon_exhausted | 120 |
| 45 large original | 5 | 2 | object_only/y-0.15 | GRASP | reference_horizon_exhausted | 39 |
| 45 large original | 8 | 0 | object_only/x+0.15 | RECOVER | phase_stalled | 116 |
| 45 large readiness | 0 | 0 | coordinated_layout/x-0.15 | RECOVER | possession_lost | 82 |
| 45 large readiness | 5 | 2 | goal_only/x+0.15 | LIFT | phase_stalled | 100 |
| 45 large readiness | 5 | 2 | goal_only/y+0.15 | LIFT | phase_stalled | 100 |
| 45 large readiness | 5 | 2 | goal_only/y+0.20 | LIFT | phase_stalled | 100 |
| 45 large readiness | 5 | 2 | object_only/y-0.15 | GRASP | reference_horizon_exhausted | 41 |
| 45 large readiness | 8 | 0 | object_only/x+0.15 | RECOVER | phase_stalled | 116 |
| 45 large Gemini | 0 | 0 | coordinated_layout/x-0.15 | RECOVER | possession_lost | 82 |
| 45 large Gemini | 5 | 2 | goal_only/x+0.15 | LIFT | phase_stalled | 100 |
| 45 large Gemini | 5 | 2 | goal_only/y+0.15 | LIFT | phase_stalled | 100 |
| 45 large Gemini | 5 | 2 | goal_only/y+0.20 | LIFT | phase_stalled | 100 |
| 45 large Gemini | 5 | 2 | object_only/y-0.15 | GRASP | reference_horizon_exhausted | 41 |
| 45 large Gemini | 8 | 0 | object_only/x+0.15 | RECOVER | phase_stalled | 116 |

## 14. Experimental limitations and comparability

| Comparison | Matched controls and remaining differences |
| --- | --- |
| Historical small replay / OFT / original MPPI | All 108 join on case IDs and manifest hashes and use the 320 cap. OFT runs from shifted observations. OFT-live hashes do not equal local-live hashes. Cases were pose validated individually on the recorded reset protocol. Budget mixed, and seven tuned episodes replaced initial Task 7 results. OFT wall time is GPU/Colab and MPPI wall time local CPU. |
| 108 original / readiness | Stored reference digests and manifest hashes match for all and live hashes for 104/108; the four mismatches are all Task 5 Init 2 (goal X+5 cm with eight workers, object X+10, X−5 and Y+5 cm with four workers). Older original and readiness runs used different system/code conditions. No speedup claim comes from this timing gap. |
| 45 large nominal replay | Replay matches both MPPI live reset hashes on 45/45 cases and the frozen manifest pose criterion on all cases. It executes the identical stored trajectory actions under the same 320-action cap. Large OFT and Gemini match replay by pose tolerance. |
| 45 large original / readiness | 45/45 identical live starts, manifest hashes, reference SHA and cap. Sequential matched optimizer, runtime and flags, with video verification outside timing. The fresh OFT Colab results match the plan, manifest and pose tolerance, with zero exact live hashes to original. |
| Gemini vs readiness | 108+45 satisfy `1e-7` pose tolerance, including the saved initial arrays compared by protocol. None is exact hash equal. Gemini's archived runtime is macOS arm64, Python 3.12.14, MuJoCo 3.8.1, robosuite 1.4.0. Its archive records source digests against a dirty method worktree. Separate historical wall measurements and API overhead apply. The model was frozen before the final 153. |
| First hard full-space / warm / cold / ref-free | 45 exact starts for first full-space vs warm and for warm vs cold/ref-free. They use K32/H5/8 in separate WSL sessions that logged memory and cumulative swap when available. The historical original row used mixed budgets and matches only 43/45 full-space live reset hashes. Ref-free intentionally changes the source/prior. |
| Sude's ablations | Exact reset and reference on all 45, same K/H. One rollout worker on a WSL2 Ubuntu 24.04 laptop at about 3.8 GB RAM, versus eight for the archived warm rerun. The code's serial/parallel parity makes planning-work comparisons useful. Wall or swap pressure may differ. |
| Elapsed and sampling | Same-machine macOS paired elapsed/physical and paired full/adaptive K grid, each with 45 exact starts per comparison, 8 configured workers and H5. K32 archival results reflect separate sessions/revisions. Inference hardware comparisons are outside this exercise. |
| Selection and generalization | Valid starts, nine supported tasks, seed 0 and repeated initial states dominate. The 45 hard subset is purposefully selected using OFT outcomes. The large benchmark uses different case membership from the small benchmark; exact displacement, task, family, support and provisional references all matter. Sampled trajectories share simulator ground truth and height-map geometry. There is no physical robot validation in the inspected results. |

Original fresh OFT used task instruction and images. MPPI methods also use live simulator object poses, contact and geometry. Performance differences do not compare policies under identical observations. The geometry tests and video review document distinct shallow-contact and undercut cases. The experiments have limited independent starts and multiple ablations. Report the paired counts and workload measures with that denominator and design.

## 15. Available figures, plots and videos

| Material | Actual path and usage |
| --- | --- |
| Interim pipeline diagram and benchmark tables | The interim report Fig. 1 and Tables I–II give the architecture and original comparison. [Interim PDF][interim] |
| Original project demo | External sibling `Project Reports/Project Progress/CS449_Group1_Project_Progress_Report_and_Demo/CS449_Group1_Project_Progress_Demo.mp4`. The bundled ZIP in `Project Progress` preserves both files. [Interim demo][interim_demo] |
| Published comparisons | `docs/presentation/media/cs449-demo-task3-task9.mp4` and `cs449-phase-adaptive-mppi-conference.mp4`, both with VTT captions. The Task 3 and 9 clips demonstrate geometry and shifted replay/OFT/MPPI behavior. [Presentation media][media] |
| Additional presentation cuts | `outputs/presentation_demo/cs449-phase-adaptive-mppi-nine-task-demo.mp4`, `cs449-phase-adaptive-mppi-nine-task-demo-task8.mp4`, `cs449-phase-adaptive-mppi-final-with-credits.mp4` and corresponding captions. These are local files. |
| Nominal recordings | `data/nominal/20261019T210917210892Z/task00_init000_seed0/{agent,wrist}.mp4` and the same paths under `task05_init002_seed0`. The nominal archive tracks two camera files per episode, 60 total. [Nominal data][nominal_data] |
| Maps and overlays | `docs/reports/heightmaps/figures/task04_init000_seed0.png` (drawer limitation), `docs/reports/heightmaps/variants/figures/task05_init002_seed0_coordinated_layout_x-0.10.png` (rim support), `task07_init000_seed0_goal_only_y-0.05.png` (stove), and `data/evaluation/libero-spatial-108/heightmaps/` reset maps for Tasks 3 and 9. [Shifted overlays][map_figs] · [Archived arrays][small] |
| Offline FSM timelines | `docs/reports/phases/annotation/figures/{task00_init000_timeline,task03_init002_native_veto,task05_init001_timeline_failure,task07_init000_false_loss}.png`. The review record also documents labeled review video generation and the visual decisions. [Phase figures][phase_figs] |
| Candidate trajectories and live phase plots | `.local/approach-align-x10-a/{geometry,planning,trajectory}.png`; `outputs/local_libero/inspect-task01-seat-recovery/contact-diagnostic.json`; archived 108 `traces/` and per-case selective/Gemini phase data in `ledger.jsonl` and state/action `.npz` traces. Inspector can draw geometry/plans and analyze executed traces. |
| Selective success, runtime and workload plots | `outputs/benchmarks/selective-readiness-holdouts/report/{success,runtime,rollouts,phase_activation}.png`. `groups.csv` and `phases.csv` include plot-ready data. |
| Matched MPPI and Gemini videos | Small readiness 108 and each of originals/readiness large 45, plus all 153 Gemini case clips. Use the archived per-case video for Task 7 goal X+5 cm as a successful adaptation example. For a difficult shared failure, use Task 5 Init 2 object X+10 cm in the small readiness and Gemini archives. Large original/readiness Task 0 coordinated X−20 cm shows a changed outcome. [Small readiness][small_select] · [Large original][large] · [Gemini][gem] |
| Large-shift standalone replay clips | All 45 saved nominal action traces were independently rendered and verified. [Replay videos](data/evaluation/libero-spatial-45-large-shifts-nominal-replay/videos/nominal_replay/) |
| Fresh OFT failure clips | `data/evaluation/libero-spatial-45-large-shifts-fresh-vla/fresh_vla/task*/videos/fresh_vla/` where present; 12/40 failures are saved. Earlier small fresh/OFT recovery sources and locally saved clips are under `outputs/benchmarks/init0/fresh_vla/`, `outputs/benchmarks/init0/task05_init002_provisional_10/` and local UI ZIP. [Fresh OFT archive][large_of] |
| Ablation and budget plotting data | `data/evaluation/libero-spatial-108-phase-ablation/*/comparison.json` and `data/evaluation/libero-spatial-108-sampling-budget/comparison.json` and their ledgers. Archived numerical comparisons and inspector views were located. Standalone publication plots for each ablation/grid were not found. [Cost guide][costs] · [Sampling archive][sample] |

## 16. Remaining incomplete experiments and evidence gaps

| Item | What is missing or superseded |
| --- | --- |
| IOC | Assigned topic mentioned in the collection request. Evidence needed to report a result includes training code/config, reference episodes/split, learned weights, scoring ledger and comparator settings. No accessible artifacts establish implementation or run status. |
| Gemini superseded pilots | Earlier text-generation pilot metrics, v5 freeze and three pre-fix final attempts are mentioned in the guide. Their raw exports were not located here. The v6 selected protocol, final results and summarized completed pilot metrics are archived. |
| Initial sweep and Task 7 configurations | The 720-entry early sweep stopped at a partial checkpoint. The original 7-case Task 7 run and its tuned replacement are both available. Fixed-setting 108-case all-method reruns and an isolated H study were unavailable. |
| Missing fresh-OFT videos | The large OFT archive includes all scored outcomes and traces, and 12 failure clips. The export lacks the other 28 failure clips. Video recovery and rendering are separate from scoring. |
| Temporary/inaccessible evidence | Some pytest and transient directories were unreadable from the default sandbox. For relevant MPPI/benchmark directories checked with read access, entries were test fixtures. Main historical evidence was recoverable from Git and the saved ZIP/manifests. No live inspector response was observed on the documented local port. |
| Modal alternative | Local `outputs/modal/run_large_shifts.py` defines an alternative fresh-OFT runner. Its two timestamped output directories contain no saved ledgers. Run/scoring status for this route is unverified. The completed 45 outcomes came from Colab. |
| Live or queued work | The 19 Nov checkpoint showed one running queue pending 18 small cases and a queued Task 7 retest. The 2 Dec UI snapshot showed reference-free running at 11/45 and elapsed paused at 0/45. Final results now supersede those historical states. The latest archives establish completion where listed. Current status for unrelated external jobs remains unknown. |

## 17. Implementation and evidence map

| Area | Code, configuration and result location |
| --- | --- |
| Nominal capture, alignment-ready traces and fresh OFT | `notebooks/01_nominal_trajectory_recording.ipynb`, `notebooks/06_fresh_vla_benchmark.ipynb`, `notebooks/06b_recover_fresh_vla_videos.ipynb`, `notebooks/07_fresh_vla_large_shifts.ipynb`, `configs/vla/`, `data/manifests/20261019T210917210892Z/`. |
| Controlled reset and evaluation | `src/phase_mppi/environment/{cases,variants}.py`, `src/phase_mppi/evaluation/{runner,ledger,methods,traces}.py`, `scripts/{build_variant_manifest,freeze_large_shift_cases,evaluate_cases,evaluation_campaign}.py`, `configs/{environment,evaluation}/`. |
| Phases, guards, target geometry, annotation and masks | `src/phase_mppi/phases/{observations,fsm,guards,targets,providers,service,annotation,alignment,masks}.py` and `configs/phases/`. |
| Maps, rollout, and costs | `src/phase_mppi/heightmaps/{scene,heightmap,clearance,diagnostics}.py`, `src/phase_mppi/controllers/{config,costs,mppi,rollouts,simulator,forward_reuse,snapshot_decoding}.py`, `configs/heightmaps/heightmap.json`, `notebooks/05_phase_adaptive_mppi.ipynb`. |
| Selective MPPI | `src/phase_mppi/evaluation/{adaptation_gate,transition_readiness,selective_method,selective_analysis}.py`, `scripts/{audit_selective_trace,run_readiness_holdouts,selective_evaluation_campaign}.py`, `configs/mppi/selective*.json`. |
| Fixed hard-scene ablations / sampling | `scripts/{run_full_space_baseline_rerun,run_elapsed_reference_campaign,cost_ablation_campaign,run_sampling_budget_campaign}.py`, `src/phase_mppi/evaluation/mppi_method.py`, local `scripts/{evaluate_phase_ablation_case,reference_free_mppi}.py`, `configs/evaluation/full-space-hard-cases.json`, `configs/mppi/{six-axis-*,ablation-*}.json`. |
| Gemini selector and campaign | `src/phase_mppi/evaluation/{gemini_decision,gemini_method,gemini_analysis}.py`, `scripts/{gemini_development,gemini_evaluation_campaign}.py`, `configs/evaluation/gemini-development-cases.json`, `data/evaluation/gemini-decision-1/{selector,development,comparison-153}.json`; per-cohort `protocol.json`, `runtime.json`, `checksums.json`, ledgers and case/video subtrees. |
| Inspector and archived queues | `scripts/inspect_case.py` and `scripts/inspector/evaluation.js`. Small Evaluation, Selective 5–10 cm, 15–20 cm, full-space, cost ablations, and Gemini selector options in the later tree. The local 2 Dec ZIP includes `ui-status/{evaluation,selective,large-shifts,full-space}.json`, `MANIFEST.json` and raw evaluator logs. |
| Main storage | `data/evaluation/libero-spatial-108/`; `libero-spatial-108-selective/`; `libero-spatial-45-large-shifts{-fresh-vla,-selective,-nominal-replay,}/`; `libero-spatial-108-{full-space,phase-ablation,sampling-budget}/`. `outputs/benchmark-archives/20261202T133241Z/{CONTENTS.txt,evaluation-tabs.zip,evaluator-logs.txt}` keeps the earlier UI state and results. |

## 18. Team contribution table

Attribution uses the interim report's `V`, named work-package roles, authored implementation and experiment materials, and PR descriptions. A checkpoint commit identifies an archived batch. Claims about running the evaluation use corroboration from the run guide, local evidence, ownership or PR. Work-package names can identify shared ownership even when one member did the archived implementation.

| Team member | Implemented components | Experiments conducted or documented by the member | Available results | Relevant branches, commits and paths | Completion status |
| --- | --- | --- | --- | --- | --- |
| **Ata Eren Kılıç** | Live manipulation FSM, grasp/possession guards, observation/target extraction and integration of reference alignment. Six-axis full-space comparator. WP01/WP03/WP05 shared roles. | FSM/guard and live phase validation; nominal setup collaboration listed in WP01. Small readiness campaign and both large MPPI campaigns have Ata's ordered checkpoint series. The interim assigns MPPI engine and initial benchmark setup to Emir. | 108 readiness 100/108; original large 41/45; readiness large 39/45. Six-axis hard comparator 38/45 in initial local archive; later matched work by Emir/Yiğit. | `ata-phase-fsm` `c073549`, `62a79b2`, `3178d3f`, `ea9278d`, `154cb62`; `b855a39`; `90b7e77`–`f0fbd72`, `c8f3c8c`–`cbecf66`; `src/phase_mppi/phases/` and small/large selective archives. [PR 2][pr2] · [PR 3][pr3] | Core, six-axis comparator and all archived campaigns complete. |
| **Muhammed Emir Eren** | OpenVLA-OFT recorder/Colab fresh inference, MPPI core and parallel rollout, phase contract integration, inspector, checkpoint campaigns and readiness selector. Large-shift freeze infrastructure and notebook. Rollout caching and WSL ablation drivers. | Nominal collection and replay/ref checks; early native pilots, Task 5 and 7 tuning, 108 comparison, K8/K32 selective development, trace audit and 28-case holdout; rollout timing; local full-space, warm/cold/ref-free ablations; large OFT import. | 28/30 nominal successes and 26 strict refs; 108 replay 9, fresh 78 and original 106; holdout readiness 26 vs original 27; hard warm 40, cold 37, reference-free 0; fresh large 5/45. | `phase-integration` `80034d6`, `phase-adaptive-mppi` `33080af`, `benchmark-runs` `c91a501`, `rollout-forward-reuse` `e14f5d4`, `c5dda83`, `f9b166c`, `a6489c5`, `d212232`, `797360b`, `deb2c1d`, `c4a3ccf`, `9eb5df1`; `outputs/benchmarks/` and `data/evaluation/`. | Reported sets complete; the final five cold cases are archived; earliest sweep partial. |
| **Serdar Kara** | Geometry-driven maps and footprint clearance, configuration/offline diagnostics, WP02/WP04 shared ownership. Gemini Decision 1 selector, prompt/feature formats, typed API, development/final campaign, analysis and UI integration. | Recorded-data map, shift and clearance tests; five Decision 1 development pilots and LIFT feature repair, final small and large Gemini comparisons. | 30/30 offline map validation; 420/420 shifts and 49/49 ordered checks; all v6 pilots 6/6 for both selectors; Gemini 102/108 and 39/45 with 153 scored matched pairs and saved clips. | `heightmaps-clearance` `6f631bb`; `gemini-decision-1` `00cd006`, `a7a8bcd`, `74d839b`, `8a8f889`, `69f473f`; `docs/reports/heightmaps/` and `data/evaluation/gemini-decision-1/`. [PR 14][pr14] | Map and Gemini v6 complete; raw superseded-pilot files unavailable. |
| **Sude Ergün** | Phase-specific action masks, offline annotation using Ata's FSM, event/progress alignment, manual review videos and cost ablation modes/runner/inspector. | 30-case phase annotation and self-alignment; 16 video reviews; no-height-map and no-nominal-cost smoke and full 45-case runs with one worker. | Zero illegal transitions/errors, 26 strict segment tables (27 provisional), 99.4–100% self-alignment; ablations 43/45 and 42/45 vs warm 40/45, all exact resets. | `sude-phase-masks` `6f8aabb`, `ac27f80`, `221835d`, `ca16c3f`; `cost-ablation-experiments` `30a16a9`, `676e0f8`; `docs/reports/phases/annotation/` and `data/evaluation/libero-spatial-108-phase-ablation/{no-heightmap,no-nominal-cost}/`. [PR 6][pr6] · [PR 12][pr12] | Both cost studies complete; manual review completed on 16/30 cases. |
| **Yusuf Yiğit Korkmaz** | Scene variants, reproducible reset, paired evaluator/ledger, height-map live refresh and shifted parity; elapsed-reference policy and fixed-H sampling campaign. | 750-case manifest and replay evaluator with Task 0 repeat, six live map checks and all 436 settled variants, paired elapsed alignment, K4/8/16/32 grid (360 trials). | 466 verified resets, early replay 52/378, 436/436 map checks and 2,976 preview/replay control steps without stale refresh, 37/45 elapsed vs 40/45 physical. Full/adaptive outcomes 41/40, 38/43, 40/39, 40/40. | `5409b09`, `1e4c4c2`, `a380adc`; `heightmaps-clearance` `44ed9b0`, `81ffff2`; `heightmaps-variants` `56de07f`; `elapsed-step-reference-alignment` `f3b7112`, `70a0155`; `sampling-budget-comparison` `5d3c62d`. [PR 7][pr7] · [PR 11][pr11] · [PR 13][pr13] | Documented checks, elapsed baseline pair and all four budgets complete. |

## Appendix A. Case outcomes for the 108 small shifts

All cases are seed 0. S means native success and F means a scored native failure. The variant IDs preserve signed axis and meters. The individual runtime, steps, hashes and failure records are available from the cited cohort ledgers. [Original][small] · [Readiness][small_select] · [Gemini][gem]

| Task | Init | Variant | Replay | Fresh OFT | Original | Readiness | Gemini |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | coordinated_layout/x+0.10 | F | S | S | S | S |
| 0 | 0 | coordinated_layout/x-0.10 | F | S | S | S | S |
| 0 | 0 | coordinated_layout/y+0.05 | F | S | S | S | S |
| 0 | 0 | coordinated_layout/y+0.10 | F | S | S | S | S |
| 0 | 0 | coordinated_layout/y-0.10 | S | S | S | S | S |
| 0 | 0 | goal_only/x+0.10 | F | S | S | S | S |
| 0 | 0 | goal_only/y+0.10 | F | F | S | S | S |
| 0 | 0 | goal_only/y-0.05 | F | S | S | S | S |
| 0 | 0 | object_only/y-0.05 | F | S | S | F | S |
| 1 | 0 | coordinated_layout/x+0.10 | F | F | S | S | S |
| 1 | 0 | coordinated_layout/x-0.05 | F | F | S | S | S |
| 1 | 0 | coordinated_layout/x-0.10 | F | F | S | S | S |
| 1 | 0 | coordinated_layout/y+0.10 | F | F | S | S | S |
| 1 | 0 | coordinated_layout/y-0.05 | F | S | S | S | S |
| 1 | 0 | goal_only/x+0.10 | F | S | S | S | S |
| 1 | 0 | goal_only/x-0.10 | F | S | S | S | S |
| 1 | 0 | goal_only/y+0.10 | F | S | S | S | S |
| 1 | 0 | object_only/x+0.10 | F | S | S | S | S |
| 1 | 0 | object_only/x-0.10 | F | F | S | S | S |
| 1 | 0 | object_only/y+0.05 | F | S | S | S | S |
| 2 | 0 | coordinated_layout/x+0.05 | S | S | S | S | S |
| 2 | 0 | coordinated_layout/x-0.05 | F | S | S | S | S |
| 2 | 0 | coordinated_layout/y+0.05 | F | S | S | S | S |
| 2 | 0 | coordinated_layout/y-0.05 | F | S | S | S | S |
| 2 | 0 | goal_only/x+0.05 | F | S | S | S | S |
| 2 | 0 | goal_only/x+0.10 | F | F | S | S | S |
| 2 | 0 | goal_only/y-0.05 | F | S | S | S | S |
| 2 | 0 | object_only/x+0.05 | F | S | S | S | S |
| 2 | 0 | object_only/x-0.05 | F | S | S | S | S |
| 2 | 0 | object_only/y+0.05 | F | S | S | S | S |
| 2 | 0 | object_only/y-0.05 | F | S | S | S | S |
| 3 | 0 | coordinated_layout/x+0.05 | S | S | S | S | S |
| 3 | 0 | coordinated_layout/x+0.10 | F | S | S | S | S |
| 3 | 0 | coordinated_layout/x-0.05 | F | S | S | S | S |
| 3 | 0 | coordinated_layout/x-0.10 | F | S | S | S | S |
| 3 | 0 | coordinated_layout/y+0.05 | S | S | S | S | S |
| 3 | 0 | coordinated_layout/y+0.10 | S | F | S | S | S |
| 3 | 0 | coordinated_layout/y-0.05 | F | S | S | S | S |
| 3 | 0 | coordinated_layout/y-0.10 | F | F | S | S | S |
| 3 | 0 | goal_only/x+0.05 | F | S | S | S | S |
| 3 | 0 | goal_only/x+0.10 | F | F | S | S | S |
| 3 | 0 | goal_only/x-0.05 | F | S | S | F | S |
| 3 | 0 | goal_only/x-0.10 | F | F | S | S | S |
| 3 | 0 | goal_only/y+0.05 | F | S | S | S | S |
| 3 | 0 | goal_only/y+0.10 | F | S | S | S | S |
| 3 | 0 | goal_only/y-0.05 | F | S | S | S | S |
| 3 | 0 | object_only/x+0.05 | F | F | S | S | S |
| 3 | 0 | object_only/x+0.10 | F | S | S | S | S |
| 3 | 0 | object_only/x-0.05 | F | S | S | S | S |
| 3 | 0 | object_only/x-0.10 | F | S | S | S | S |
| 3 | 0 | object_only/y+0.05 | F | S | S | S | S |
| 3 | 0 | object_only/y-0.05 | S | S | S | S | S |
| 3 | 0 | object_only/y-0.10 | F | S | S | S | S |
| 5 | 2 | coordinated_layout/x-0.10 | F | F | F | F | F |
| 5 | 2 | coordinated_layout/y+0.05 | F | F | S | S | S |
| 5 | 2 | coordinated_layout/y-0.10 | F | F | S | S | S |
| 5 | 2 | goal_only/x+0.05 | F | S | S | F | F |
| 5 | 2 | goal_only/x-0.10 | F | F | S | F | F |
| 5 | 2 | goal_only/y+0.10 | F | F | S | F | F |
| 5 | 2 | goal_only/y-0.05 | F | S | S | F | F |
| 5 | 2 | object_only/x+0.10 | F | S | F | F | F |
| 5 | 2 | object_only/x-0.05 | F | F | S | S | S |
| 5 | 2 | object_only/y+0.05 | F | S | S | S | S |
| 6 | 0 | coordinated_layout/x+0.05 | S | S | S | S | S |
| 6 | 0 | coordinated_layout/x-0.05 | F | S | S | S | S |
| 6 | 0 | coordinated_layout/x-0.10 | F | S | S | S | S |
| 6 | 0 | coordinated_layout/y+0.05 | F | S | S | S | S |
| 6 | 0 | coordinated_layout/y+0.10 | F | F | S | S | S |
| 6 | 0 | coordinated_layout/y-0.05 | F | S | S | S | S |
| 6 | 0 | goal_only/x+0.05 | F | S | S | S | S |
| 6 | 0 | goal_only/x+0.10 | F | F | S | S | S |
| 6 | 0 | goal_only/x-0.05 | F | S | S | S | S |
| 6 | 0 | goal_only/x-0.10 | F | F | S | S | S |
| 6 | 0 | goal_only/y+0.05 | F | S | S | S | S |
| 6 | 0 | goal_only/y+0.10 | F | F | S | S | S |
| 6 | 0 | goal_only/y-0.05 | F | S | S | S | S |
| 6 | 0 | object_only/x+0.05 | F | S | S | S | S |
| 6 | 0 | object_only/x-0.05 | S | S | S | S | S |
| 6 | 0 | object_only/x-0.10 | F | S | S | S | S |
| 6 | 0 | object_only/y-0.05 | F | S | S | S | S |
| 7 | 0 | goal_only/x+0.05 | F | S | S | S | S |
| 7 | 0 | goal_only/x+0.10 | F | F | S | S | S |
| 7 | 0 | goal_only/x-0.05 | F | S | S | S | S |
| 7 | 0 | goal_only/x-0.10 | F | S | S | S | S |
| 7 | 0 | goal_only/y+0.05 | F | S | S | S | S |
| 7 | 0 | goal_only/y+0.10 | F | F | S | S | S |
| 7 | 0 | goal_only/y-0.05 | F | S | S | S | S |
| 8 | 0 | coordinated_layout/x+0.05 | F | S | S | S | S |
| 8 | 0 | coordinated_layout/x+0.10 | F | S | S | S | S |
| 8 | 0 | coordinated_layout/x-0.05 | F | S | S | S | S |
| 8 | 0 | coordinated_layout/x-0.10 | F | F | S | S | S |
| 8 | 0 | coordinated_layout/y+0.05 | F | S | S | S | S |
| 8 | 0 | coordinated_layout/y+0.10 | F | F | S | S | S |
| 8 | 0 | coordinated_layout/y-0.05 | F | S | S | S | S |
| 8 | 0 | coordinated_layout/y-0.10 | S | S | S | S | S |
| 8 | 0 | goal_only/x+0.05 | F | S | S | S | S |
| 8 | 0 | goal_only/x+0.10 | F | S | S | S | S |
| 8 | 0 | goal_only/x-0.10 | F | S | S | S | S |
| 8 | 0 | object_only/x+0.10 | F | S | S | S | S |
| 8 | 0 | object_only/x-0.05 | F | S | S | S | S |
| 8 | 0 | object_only/y+0.05 | F | S | S | S | S |
| 9 | 0 | goal_only/x+0.05 | F | S | S | S | S |
| 9 | 0 | goal_only/x+0.10 | F | F | S | S | S |
| 9 | 0 | goal_only/x-0.05 | F | F | S | S | S |
| 9 | 0 | goal_only/x-0.10 | F | F | S | S | S |
| 9 | 0 | goal_only/y+0.05 | F | S | S | S | S |
| 9 | 0 | goal_only/y+0.10 | F | F | S | S | S |
| 9 | 0 | goal_only/y-0.05 | F | S | S | S | S |

## Appendix B. Case outcomes for the 45 large shifts

All cases are seed 0. The listing preserves the signed intermediate 16, 17 and 19 cm shifts. [Frozen manifest][frozen_large]

| Task | Init | Variant | Replay | Fresh OFT | Original | Readiness | Gemini |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | coordinated_layout/x-0.15 | F | F | F | F | F |
| 0 | 0 | coordinated_layout/x-0.20 | F | F | F | S | S |
| 0 | 0 | coordinated_layout/y+0.15 | F | F | S | S | S |
| 0 | 0 | coordinated_layout/y+0.20 | F | F | S | S | S |
| 0 | 0 | goal_only/x+0.15 | F | S | S | S | S |
| 1 | 0 | coordinated_layout/x-0.20 | F | F | S | S | S |
| 1 | 0 | goal_only/x+0.15 | F | F | S | S | S |
| 1 | 0 | goal_only/y+0.15 | F | S | S | S | S |
| 1 | 0 | goal_only/y+0.20 | F | F | S | S | S |
| 1 | 0 | object_only/x+0.15 | F | S | S | S | S |
| 2 | 0 | goal_only/x-0.15 | F | F | S | S | S |
| 2 | 0 | goal_only/x-0.16 | F | F | S | S | S |
| 2 | 0 | goal_only/y+0.19 | F | F | S | S | S |
| 2 | 0 | goal_only/y+0.20 | F | F | S | S | S |
| 2 | 1 | goal_only/x+0.15 | F | F | S | S | S |
| 3 | 0 | coordinated_layout/y+0.15 | F | F | S | S | S |
| 3 | 0 | goal_only/x-0.15 | F | F | S | S | S |
| 3 | 0 | goal_only/y+0.15 | F | F | S | S | S |
| 3 | 0 | goal_only/y+0.20 | F | F | S | S | S |
| 3 | 0 | object_only/x-0.20 | F | F | S | S | S |
| 5 | 2 | coordinated_layout/y+0.20 | F | F | S | S | S |
| 5 | 2 | goal_only/x+0.15 | F | F | S | F | F |
| 5 | 2 | goal_only/y+0.15 | F | F | S | F | F |
| 5 | 2 | goal_only/y+0.20 | F | F | S | F | F |
| 5 | 2 | object_only/y-0.15 | F | S | F | F | F |
| 6 | 0 | coordinated_layout/y+0.15 | F | F | S | S | S |
| 6 | 0 | goal_only/x-0.15 | F | F | S | S | S |
| 6 | 0 | goal_only/y+0.15 | F | F | S | S | S |
| 6 | 0 | goal_only/y+0.20 | F | F | S | S | S |
| 6 | 0 | object_only/x-0.20 | F | F | S | S | S |
| 7 | 0 | goal_only/x+0.15 | F | F | S | S | S |
| 7 | 0 | goal_only/y+0.15 | F | F | S | S | S |
| 7 | 0 | goal_only/y+0.16 | F | F | S | S | S |
| 7 | 0 | goal_only/y+0.17 | F | F | S | S | S |
| 7 | 0 | goal_only/y+0.20 | F | F | S | S | S |
| 8 | 0 | coordinated_layout/x-0.15 | F | F | S | S | S |
| 8 | 0 | coordinated_layout/x-0.20 | F | F | S | S | S |
| 8 | 0 | coordinated_layout/y-0.15 | F | S | S | S | S |
| 8 | 0 | coordinated_layout/y-0.20 | F | F | S | S | S |
| 8 | 0 | object_only/x+0.15 | F | F | F | F | F |
| 9 | 0 | goal_only/x+0.15 | F | F | S | S | S |
| 9 | 0 | goal_only/y+0.15 | F | F | S | S | S |
| 9 | 0 | goal_only/y+0.16 | F | F | S | S | S |
| 9 | 0 | goal_only/y+0.17 | F | F | S | S | S |
| 9 | 0 | goal_only/y+0.20 | F | F | S | S | S |

## Appendix C. Local engineering and earlier evaluation ledgers

These are source directory names for the saved JSONL records, with their measured workloads and status. Some comparison directories repackage the same runs. A runtime error, skipped case or invalid manifest entry remains outside the scored denominator. Detailed single-case trajectories and phase/guard fields are in the accompanying `run.json`, `summary.json` and traces when present. Nominal collection in `data/manifests/20261019T210917210892Z/attempts.jsonl` has measured **51.32 s mean / 45.71 s median**, across all 30 completed recordings. Recorder timings include their recording workload.

| Local result directory | Method | Ledger status counts | Wall s mean / med | Plan s mean / med | Candidates Σ | Hyp. steps Σ | Real steps Σ | K/H/workers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `outputs/local_libero/comparison-707ce79ecd0644b2916920009fa30aa4` | nominal_replay | failure=1 / success=1 | 4.56 / 4.56 | 0.00 / 0.00 | 0 | 0 | 156 | — |
| `outputs/local_libero/comparison-707ce79ecd0644b2916920009fa30aa4` | phase_adaptive_mppi | failure=2 | 44.47 / 44.47 | 37.84 / 37.84 | 204 | 588 | 48 | 4/3/? |
| `outputs/local_libero/default-first-20261117-210934` | phase_adaptive_mppi | failure=1 | 694.93 / 694.93 | 679.05 / 679.05 | 772 | 5,964 | 12 | 64/12/? |
| `outputs/local_libero/frozen-variant-sweep/shards/pilot-task00-retry01` | phase_adaptive_mppi | failure=1 | 103.94 / 103.94 | 89.75 / 89.75 | 772 | 5,964 | 12 | 64/12/? |
| `outputs/local_libero/frozen-variant-sweep/shards/pilot-task01-retry01` | phase_adaptive_mppi | failure=1 | 158.66 / 158.66 | 143.37 / 143.37 | 1,092 | 9,740 | 17 | 64/12/? |
| `outputs/local_libero/frozen-variant-sweep/shards/pilot-task02-retry01` | phase_adaptive_mppi | failure=1 | 611.32 / 611.32 | 577.22 / 577.22 | 5,124 | 33,996 | 80 | 64/12/? |
| `outputs/local_libero/frozen-variant-sweep/shards/pilot-task03-retry01` | phase_adaptive_mppi | failure=1 | 159.32 / 159.32 | 144.30 / 144.30 | 1,092 | 8,652 | 17 | 64/12/? |
| `outputs/local_libero/frozen-variant-sweep/shards/pilot-task07` | phase_adaptive_mppi | failure=1 | 38.56 / 38.56 | 13.26 / 13.26 | 260 | 588 | 4 | 64/12/? |
| `outputs/local_libero/frozen-variant-sweep/shards/task00-init000` | phase_adaptive_mppi | invalid_case=5 | — | — | — | — | — | — |
| `outputs/local_libero/frozen-variant-sweep/shards/task00-init000-retry01` | phase_adaptive_mppi | failure=1 / invalid_case=2 | 91.37 / 91.37 | 81.45 / 81.45 | 772 | 5,964 | 12 | 64/12/? |
| `outputs/local_libero/inspect-task00-contact` | phase_adaptive_mppi | failure=1 | 38.26 / 38.26 | 0.44 / 0.44 | 4 | 12 | 76 | 64/12/? |
| `outputs/local_libero/inspect-task01-contact` | phase_adaptive_mppi | failure=1 | 22.37 / 22.37 | 0.29 / 0.29 | 4 | 12 | 61 | 64/12/? |
| `outputs/local_libero/inspect-task01-grasp-recovery` | phase_adaptive_mppi | failure=1 | 800.59 / 800.59 | 754.14 / 754.14 | 2,692 | 30,504 | 105 | 64/12/? |
| `outputs/local_libero/inspect-task01-release-recovery` | phase_adaptive_mppi | failure=1 | 42.13 / 42.13 | 0.39 / 0.39 | 4 | 12 | 105 | 64/12/? |
| `outputs/local_libero/inspect-task01-seat-recovery` | phase_adaptive_mppi | success=1 | 31.90 / 31.90 | 1.92 / 1.92 | 68 | 76 | 106 | 64/12/? |
| `outputs/local_libero/move-above-hold-validation-20261117-212918/task00` | phase_adaptive_mppi | failure=1 | 524.92 / 524.92 | 503.79 / 503.79 | 3,332 | 35,724 | 52 | 64/12/? |
| `outputs/local_libero/move-above-hold-validation-20261117-212918/task00-cooler` | phase_adaptive_mppi | failure=1 | 642.86 / 642.86 | 605.70 / 605.70 | 5,572 | 37,452 | 87 | 64/12/? |
| `outputs/local_libero/move-above-hold-validation-20261117-212918/task01` | phase_adaptive_mppi | failure=1 | 441.28 / 441.28 | 415.57 / 415.57 | 2,948 | 31,116 | 61 | 64/12/? |
| `outputs/local_libero/move-above-hold-validation-20261117-212918/task03` | phase_adaptive_mppi | failure=1 | 654.15 / 654.15 | 629.78 / 629.78 | 3,652 | 39,564 | 57 | 64/12/? |
| `outputs/local_libero/move-above-hold-validation-20261117-212918/task07` | phase_adaptive_mppi | failure=1 | 1,014.76 / 1,014.76 | 977.64 / 977.64 | 6,148 | 56,524 | 109 | 64/12/? |
| `outputs/local_libero/one-shift-per-task-20261118-020645/task04` | phase_adaptive_mppi | skipped=1 | — | — | — | — | — | — |
| `outputs/local_libero/one-shift-per-task-20261118-020645/task05` | phase_adaptive_mppi | failure=1 | 769.72 / 769.72 | 742.92 / 742.92 | 1,668 | 19,404 | 25 | 64/12/? |
| `outputs/local_libero/paired-smoke-20261117T180039Z` | nominal_replay | failure=1 / success=1 | 4.56 / 4.56 | 0.00 / 0.00 | 0 | 0 | 156 | — |
| `outputs/local_libero/paired-smoke-20261117T180039Z` | phase_adaptive_mppi | failure=2 | 44.47 / 44.47 | 37.84 / 37.84 | 204 | 588 | 48 | 4/3/? |
| `outputs/local_libero/reference-hold-retest-20261118/task00` | phase_adaptive_mppi | failure=1 | 1,004.25 / 1,004.25 | 957.77 / 957.77 | 4,868 | 33,932 | 76 | 64/12/? |
| `outputs/local_libero/reference-hold-retest-20261118/task03` | phase_adaptive_mppi | failure=1 | 935.97 / 935.97 | 901.83 / 901.83 | 3,012 | 30,924 | 47 | 64/12/? |
| `outputs/local_libero/reference-hold-retest-20261118/task03-prefix-approach` | phase_adaptive_mppi | failure=1 | 324.54 / 324.54 | 293.00 / 293.00 | 1,284 | 13,324 | 83 | 64/12/? |
| `outputs/local_libero/reference-hold-retest-20261118/task03-prefix-lift` | phase_adaptive_mppi | success=1 | 430.18 / 430.18 | 384.49 / 384.49 | 1,540 | 17,110 | 109 | 64/12/? |
| `outputs/local_libero/reference-hold-retest-20261118/task07` | phase_adaptive_mppi | success=1 | 1,682.12 / 1,682.12 | 1,618.65 / 1,618.65 | 6,660 | 66,560 | 120 | 64/12/? |
| `outputs/local_libero/reference-hold-retest-20261118/task07-prefix-diagnostic` | phase_adaptive_mppi | runtime_error=1 | — | — | — | — | — | — |
| `outputs/local_libero/reference-hold-retest-20261118/task07-prefix-final` | phase_adaptive_mppi | success=1 | 198.72 / 198.72 | 138.60 / 138.60 | 388 | 4,503 | 119 | 64/12/? |
| `outputs/local_libero/reference-hold-retest-20261118/task07-prefix-recheck` | phase_adaptive_mppi | success=1 | 211.47 / 211.47 | 151.95 / 151.95 | 388 | 4,503 | 119 | 64/12/? |
| `outputs/local_libero/smoke-20261117T175618Z` | nominal_replay | success=1 | 61.16 / 61.16 | 0.00 / 0.00 | 0 | 0 | 78 | — |
| `outputs/local_libero/verified-comparison-4f50a4ecdb364d0284b7ce1f8a4e2f97` | nominal_replay | failure=1 / success=1 | 4.56 / 4.56 | 0.00 / 0.00 | 0 | 0 | 156 | — |
| `outputs/local_libero/verified-comparison-4f50a4ecdb364d0284b7ce1f8a4e2f97` | phase_adaptive_mppi | failure=2 | 44.47 / 44.47 | 37.84 / 37.84 | 204 | 588 | 48 | 4/3/? |
| `outputs/mppi/forward-reuse-20261123-153227/reuse` | phase_adaptive_mppi | success=1 | 161.21 / 161.21 | 140.70 / 140.70 | 3,172 | 15,852 | 118 | 32/5/8 |
| `outputs/mppi/forward-reuse-20261123-153227/reuse-active` | phase_adaptive_mppi | success=1 | 151.92 / 151.92 | 126.95 / 126.95 | 3,172 | 15,852 | 118 | 32/5/8 |
| `outputs/mppi/forward-reuse-20261123-153227/stock` | phase_adaptive_mppi | success=1 | 171.42 / 171.42 | 147.42 / 147.42 | 3,172 | 15,852 | 118 | 32/5/8 |
| `outputs/mppi/opt-in-caches-20261123-160524/both` | phase_adaptive_mppi | success=1 | 138.11 / 138.11 | 118.77 / 118.77 | 3,172 | 15,852 | 118 | 32/5/8 |
| `outputs/mppi/opt-in-caches-verified-20261123-161222/both` | phase_adaptive_mppi | success=1 | 151.40 / 151.40 | 130.20 / 130.20 | 3,172 | 15,852 | 118 | 32/5/8 |
| `outputs/benchmarks/init0/evaluation_runs/transport-fix-v1/validation-task00-20261118T232416` | phase_adaptive_mppi | success=1 | 267.10 / 267.10 | 213.83 / 213.83 | 3,844 | 30,723 | 139 | 32/8/4 |
| `outputs/benchmarks/init0/task5-grasp-probes/gate-20261119T002606` | phase_adaptive_mppi | failure=1 | 18.64 / 18.64 | 0.00 / 0.00 | 0 | 0 | 136 | 48/8/4 |
| `outputs/benchmarks/init0/task5-grasp-probes/seated-20261119T002858` | phase_adaptive_mppi | failure=1 | 96.87 / 96.87 | 68.77 / 68.77 | 916 | 7,308 | 153 | 48/8/4 |
| `outputs/benchmarks/init0/task5-grasp-probes/settle-20261119T002741` | phase_adaptive_mppi | failure=1 | 20.68 / 20.68 | 0.00 / 0.00 | 0 | 0 | 136 | 48/8/4 |
| `outputs/benchmarks/init0/task5-grasp-probes/steady-20261119T003259` | phase_adaptive_mppi | failure=1 | 103.74 / 103.74 | 74.19 / 74.19 | 964 | 7,692 | 154 | 48/8/4 |
| `.local/full-space-review-task0-y05` | full_space_mppi | success=1 | 156.49 / 156.49 | 133.36 / 133.36 | 3,716 | 18,027 | 119 | 32/5/8 |
| `.local/full-space-review-task0-y05` | phase_adaptive_mppi | success=1 | 178.62 / 178.62 | 152.77 / 152.77 | 3,140 | 15,692 | 117 | 32/5/8 |
| `.local/full-space-review-task0-y05-reversed` | full_space_mppi | success=1 | 166.97 / 166.97 | 143.60 / 143.60 | 3,716 | 18,027 | 119 | 32/5/8 |
| `.local/full-space-review-task0-y05-reversed` | phase_adaptive_mppi | success=1 | 152.38 / 152.38 | 130.73 / 130.73 | 3,140 | 15,692 | 117 | 32/5/8 |
| `.local/full-space-review-task0-y05-reversed` | selective_phase_adaptive_mppi | success=1 | 133.59 / 133.59 | 114.63 / 114.63 | 2,949 | 14,735 | 115 | 32/5/8 |

### Saved inspector parameter-tuning trials

The configuration and cost fields appear in each status file. These rows summarize saved single-case episodes or partial UI status. The 8-worker Task 2 live-tail folder has no final score, while its four-worker follow-up scored a PLACE penetration failure.

| Snapshot | Task/init and variant | Outcome | Failure phase | Reason | Real steps | K/H/workers | Wall s | Plan s | Candidates | Hyp. steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [approach-align-x10-a](.local/approach-align-x10-a/status.json) | 0/0 coordinated_layout/x+0.10 | success | — | — | 114 | 32/8/8 | 234.03 | 205.29 | 3140 | 23554 |
| [task2-x10-gripper-and-place](.local/task2-x10-gripper-and-place/status.json) | 2/0 goal_only/x+0.10 | success | — | — | 137 | 64/8/4 | 433.97 | 409.06 | 7620 | 60425 |
| [task2-x10-live-gripper-tail](.local/task2-x10-live-gripper-tail/status.json) | 2/0 goal_only/x+0.10 | Historical running snapshot; no scored result | — | — | — | 64/8/8 | — | — | — | — |
| [task2-x10-live-gripper-tail-4](.local/task2-x10-live-gripper-tail-4/status.json) | 2/0 goal_only/x+0.10 | failure | PLACE | plate_penetration | 118 | 64/8/4 | 368.12 | 344.09 | 6532 | 52236 |
| [task3-x10-phase-progress](.local/task3-x10-phase-progress/status.json) | 3/0 object_only/x+0.10 | success | — | — | 233 | 32/8/4 | 457.01 | 414.56 | 6948 | 55213 |
| [task5-init2-nominal-grasp-verification](.local/task5-init2-nominal-grasp-verification/status.json) | 5/2 nominal | success | — | — | 130 | 64/8/4 | 396.67 | 374.27 | 6468 | 50892 |
| [task9-x10-place-centering-cost](.local/task9-x10-place-centering-cost/status.json) | 9/0 goal_only/x+0.10 | success | — | — | 125 | 32/8/4 | 253.29 | 229.38 | 3524 | 28000 |

The one-shift-per-task pilot selected ten cases at K64/H12 with bounded MOVE_ABOVE/PLACE holds (40/24 steps) and goal weight 1. Its result file saves Task 4 skipped with an unsupported phase profile and Task 5 Init 2 coordinated Y−5 cm failed in APPROACH after 25 steps. The other planned cases lack results in that pilot file. [Selection](outputs/local_libero/one-shift-per-task-20261118-020645/selection.json) · [Saved results](outputs/local_libero/one-shift-per-task-20261118-020645/results.json)

## Appendix D. GitHub references checked

| Remote branch | Tip on 9 December |
| --- | --- |
| `main` | `352b79d` |
| `ata-phase-fsm` | `62a79b2` |
| `benchmark-runs` | `c91a501` |
| `colab-video-recovery` | `27c6d12` |
| `cost-ablation-experiments` | `676e0f8` |
| `elapsed-step-reference-alignment` | `70a0155` |
| `gemini-decision-1` | `69f473f` |
| `heightmaps-clearance` | `81ffff2` |
| `heightmaps-variants` | `56de07f` |
| `phase-adaptive-mppi` | `33080af` |
| `phase-integration` | `80034d6` |
| `rollout-forward-reuse` | `e14f5d4` |
| `sampling-budget-comparison` | `5d3c62d` |
| `sude-phase-masks` | `ca16c3f` |

The six local branches (`benchmark-runs`, `codex/large-shift-fresh-vla`, `main`, `phase-adaptive-mppi`, `phase-integration` and `rollout-forward-reuse`) and 14 PR heads were inspected through Git history. GitHub listed 14 PRs, zero separate issues, zero Actions artifacts and zero releases at the snapshot. Evaluation checkpoints are Git trees and manifests, supplemented by local ZIPs. Git hashes, case counts and archive/ledger consistency are distinct from reproducing a run. The initial evidence audit launched no simulator. The standalone replay update later executed the 45 missing episodes and verified videos. Older results are preserved.

[nominal]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/tree/352b79daa712e2ad2789d117299b792599f18498/data/manifests/20261019T210917210892Z
[nominal_data]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/tree/352b79daa712e2ad2789d117299b792599f18498/data/nominal/20261019T210917210892Z
[recorder]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/docs/setup/nominal_dataset.md
[variants]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/docs/reports/variants/acceptance.md
[evaluator]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/docs/reports/evaluation/acceptance.md
[annotation]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/docs/reports/phases/annotation_review.md
[maps]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/docs/reports/heightmaps/acceptance.md
[maps_shift]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/docs/reports/heightmaps/variants/summary.json
[core_checks]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/docs/reports/mppi/recorded_checks.json
[small]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/tree/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108
[small_select]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/tree/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-selective
[frozen_large]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/tree/352b79daa712e2ad2789d117299b792599f18498/data/manifests/variants/shift-15-20cm
[large]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/tree/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-45-large-shifts
[large_select]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/tree/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-45-large-shifts-selective
[large_of]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/tree/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-45-large-shifts-fresh-vla
[full]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/tree/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-full-space
[warm]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/tree/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-phase-ablation/warm-start
[cold]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/tree/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-phase-ablation/cold-start
[no_ref]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/tree/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-phase-ablation/reference-free
[elapsed]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/tree/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-phase-ablation/elapsed-reference
[costs]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/docs/setup/cost_ablations.md
[sample]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/tree/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/libero-spatial-108-sampling-budget
[rule]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/docs/setup/selective_mppi.md
[readiness]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/docs/setup/selective_readiness.md
[holdout]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/docs/setup/selective_holdout_evaluation.md
[gem_dev]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/gemini-decision-1/development.json
[gem_all]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/gemini-decision-1/comparison-153.json
[gem]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/tree/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/gemini-decision-1
[gem_code]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/src/phase_mppi/evaluation/gemini_method.py
[gem_freeze]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/data/evaluation/gemini-decision-1/selector.json
[core]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/src/phase_mppi/controllers/mppi.py
[cost_code]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/src/phase_mppi/controllers/costs.py
[gate]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/src/phase_mppi/evaluation/adaptation_gate.py
[transition]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/src/phase_mppi/evaluation/transition_readiness.py
[driver]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/src/phase_mppi/evaluation/mppi_method.py
[align]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/src/phase_mppi/phases/alignment.py
[workflow]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/docs/setup/benchmark_runs.md
[inspector]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/352b79daa712e2ad2789d117299b792599f18498/docs/setup/inspect_case.md
[media]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/tree/352b79daa712e2ad2789d117299b792599f18498/docs/presentation/media
[map_figs]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/tree/352b79daa712e2ad2789d117299b792599f18498/docs/reports/heightmaps/variants/figures
[phase_figs]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/tree/352b79daa712e2ad2789d117299b792599f18498/docs/reports/phases/annotation/figures
[pr2]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/pull/2
[pr3]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/pull/3
[pr6]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/pull/6
[pr7]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/pull/7
[pr11]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/pull/11
[pr12]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/pull/12
[pr13]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/pull/13
[pr14]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/pull/14
[large_replay]: data/evaluation/libero-spatial-45-large-shifts-nominal-replay/README.md
[large_replay_reset]: data/evaluation/libero-spatial-45-large-shifts-nominal-replay/reset_verification.json
[large_replay_comparison]: data/evaluation/libero-spatial-45-large-shifts-nominal-replay/comparison/comparison.json
[remote]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/commits/352b79daa712e2ad2789d117299b792599f18498/
[reuse_branch]: https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/tree/e14f5d4c4986876d974b69ef529361319ffbb89f
[interim]: ../Project%20Reports/Project%20Progress/CS449_Group1_Project_Progress_Report_and_Demo/CS449_Group1_Project_Progress_Report.pdf
[interim_demo]: ../Project%20Reports/Project%20Progress/CS449_Group1_Project_Progress_Report_and_Demo/CS449_Group1_Project_Progress_Demo.mp4
