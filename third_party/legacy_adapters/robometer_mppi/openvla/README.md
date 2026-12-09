# Frozen OpenVLA-OFT worker

[`worker.py`](worker.py) loads the frozen model in its policy environment and runs BF16 inference with two cameras, robot proprioception, and the task instruction. It returns predicted chunks of eight seven-coordinate actions. [`client.py`](client.py) manages the subprocess protocol and converts raw predictions to executable LIBERO actions using the recorded bounds and gripper convention.

[Model configuration](../../../../configs/vla/README.md) · [Colab environment](../../../../docs/setup/colab.md)
