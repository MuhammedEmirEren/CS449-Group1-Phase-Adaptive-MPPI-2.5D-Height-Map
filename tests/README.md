# Tests

Test IO safety/alignment, fake recording/replay behavior and notebook packaging locally. Colab adds real import/CUDA, all-task smoke, gripper, repeated-reset and replay gates. Local passing tests are not evidence of robot-task success.
`test_heightmaps.py` uses synthetic box scenes with analytic heights;
`test_heightmaps_recorded.py` uses the Git LFS scene archives and skips without them.
