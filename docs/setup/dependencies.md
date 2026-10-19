# Dependency provenance and environment boundaries

The earlier diagnostic notebook is the starting compatibility recipe. The source
PDF's generic instruction to preserve a working setup is implemented by checking
existing environments and avoiding automatic reinstalls. Exact installed freezes
and direct-URL source revisions are saved with each Colab run.

| Environment | Starting choice | Rationale |
| --- | --- | --- |
| Local Windows | Python 3.10+, NumPy, pytest, optional plotting | Portable IO/development only |
| Colab parent | Python 3.12+, `lerobot[libero]==0.6.1` | Same simulator wrapper as previous experiment |
| OFT child | Python 3.10, Torch 2.8.0/cu128, torchvision 0.23.0, torchaudio 2.8.0 | Inherited compatibility recipe |
| OFT child NumPy | 1.26.4 | Older TensorFlow/OFT dependencies |
| OFT model | Spatial revision `6d0231af0e48c5985f1ff86908f4674b84bc049b` | Exact earlier Spatial model identity |
| OFT action config | L1, two images, proprio, 8-action chunk, 224px center crop | Matches inherited worker and checkpoint |
| OFT text/vision | custom Transformers fork, timm 0.9.10, tokenizers 0.19.1, PEFT 0.11.1 | Preserve policy compatibility |
| OFT compatibility | TensorFlow 2.15.0, TFDS 4.9.3, TF-metadata 1.14.0, Protobuf 3.20.3, W&B 0.17.7 | Preserve diagnostic notebook fixes |

`configs/vla/source_revisions.json` pins newly resolved upstream OFT,
Transformers and dlimp sources as of initialization. **The earlier notebook
cloned these branches without source SHAs**, so these newly resolved pins are
not claimed to be the exact historical Colab revisions. Validate them in Colab,
or point the notebook at the existing validated OFT environment and retain its
actual identity. Direct pins and `pip freeze` are not a universal full lockfile.

The previous source did not pin all transitive LIBERO/robosuite/MuJoCo versions.
Do not invent those versions: read installed distribution metadata and module
paths after setup, save freezes and run smoke/replay checks. A future validated
Colab run should produce a frozen known-good environment record for the team.

Upstream OFT documents Python 3.10.14/Torch 2.2.0 and a custom Transformers 4.40.1
fork for its reported A100 evaluation. The inherited Torch 2.8 recipe differs;
reproducing it is a project compatibility choice, not reproducing the paper's
hardware/software exactly. [Official OFT LIBERO instructions](https://github.com/moojink/openvla-oft/blob/main/LIBERO.md).
Upstream [setup](https://github.com/moojink/openvla-oft/blob/main/SETUP.md) includes
FlashAttention for training; this frozen inference workflow does not add a
training setup. The actual worker imports and CUDA checks decide compatibility.

The [official LIBERO repository](https://github.com/Lifelong-Robot-Learning/LIBERO)
has its own historical training setup. Mixing that recipe into the inherited
LeRobot parent environment would create a new unvalidated stack.


## Observed first Colab run, imported 2026-10-20

The imported run records a Python 3.13.15 simulator parent with LeRobot 0.6.1,
robosuite 1.4.0, MuJoCo 3.8.1, NumPy 1.26.4 and Torch 2.11.0+cu130. The separate
OFT package inventory records Torch 2.8.0+cu128, Transformers 4.40.1 (the pinned
fork), timm 0.9.10, tokenizers 0.19.1, TensorFlow 2.15.0, Protobuf 3.20.3 and
W&B 0.17.7. Parent and child package versions intentionally differ.

These are observed saved inventories, not a recommendation to upgrade either
environment. The full records are under
[data/manifests/20261019T210917210892Z](../../data/manifests/20261019T210917210892Z/README.md).
The same run produced 28 original successes and 26 strict replay-verified traces;
initial object-pose consistency still needs investigation for two successful cases.
