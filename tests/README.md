# Tests

Test IO safety/alignment, fake recording/replay behavior and notebook packaging locally. Colab adds real import/CUDA, all-task smoke, gripper, repeated-reset and replay gates. Local passing tests are not evidence of robot-task success.
`test_heightmaps.py` uses synthetic box scenes with analytic heights;
`test_heightmaps_recorded.py` uses the Git LFS scene archives and skips without them.
`test_heightmaps_variants.py` checks the variant map rules on synthetic scenes and one live shifted case.
`test_evaluation.py` checks the ledger, summaries and the trial loop with fakes;
`test_cases_live.py` and `test_evaluation_live.py` need the LIBERO runtime and skip without it.
