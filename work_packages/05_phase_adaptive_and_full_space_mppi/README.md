# 5. Phase-adaptive and full-space MPPI

The controller starts each control step with the aligned nominal action window, the live target, the phase mask, and the height map. It samples bounded corrections, predicts each candidate in a private MuJoCo simulator, and combines those candidates with weights that favor lower cost. The score includes target progress, gripper and bowl clearance, action smoothness, and deviation from the nominal actions. The live simulator executes one action before the controller updates its state and replans.

Phase-adaptive MPPI limits sampling to the translation axes relevant to the active phase. The six-axis full-space comparator samples all continuous translation and rotation axes. Both use the same seven-coordinate action interface and preserve the reference gripper command when forming sampled candidates.

The original phase-adaptive controller succeeded on **106/108** selected 5–10 cm shifts and **41/45** 15–20 cm shifts. On the separate 45-scene hard subset of the 5–10 cm benchmark, six-axis full-space MPPI succeeded on **38/45** and the phase-adaptive rerun with the same 32 samples and five-step horizon succeeded on **40/45**. The ablations test warm starting, a reference-free controller, phase alignment, individual costs, and sampling budgets. Selective methods test when online planning is needed.

[Controller source](../../src/phase_mppi/controllers/README.md) · [Runtime walkthrough](../../docs/setup/mppi.md) · [Validation record](../../docs/reports/mppi/acceptance.md) · [Full-space results](../../data/evaluation/libero-spatial-108-full-space/README.md) · [Original work-package specification](../../docs/sources/05_phase-adaptive_and_full-space_mppi.pdf)
