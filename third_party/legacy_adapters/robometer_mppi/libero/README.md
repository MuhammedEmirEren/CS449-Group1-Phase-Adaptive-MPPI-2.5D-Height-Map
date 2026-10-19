# Inherited LIBERO adapters

environment.py preserves LeRobot 0.6.1 cameras, proprioception and action bounds. state.py saves MuJoCo and controller/gripper bookkeeping. The task0_trial sensor-cache extension wraps these snapshots in step 1; strict MPPI rollout isolation is still a future runtime gate.
