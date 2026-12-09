# Legacy adapter bundle

The nominal recorder and native rollout backend depend on simulator features that must match the original recording environment. This directory preserves the relevant LIBERO environment and snapshot adapters, the persistent OpenVLA-OFT worker, and a supplemental snapshot extension.

| Component | Role |
| --- | --- |
| [LIBERO adapters](robometer_mppi/libero/README.md) | Cameras, proprioception, action bounds, and simulator snapshots |
| [OpenVLA-OFT adapters](robometer_mppi/openvla/README.md) | Model process and conversion to executable actions |
| [Snapshot extension](task0_trial/README.md) | Additional controller, sensor, and observation-cache state |

[File origins and checksums](provenance.json)
