# Project video and demonstrations

[Watch the 4:45 presentation](media/cs449-phase-adaptive-mppi-conference.mp4) · [English captions](media/cs449-phase-adaptive-mppi-conference.vtt) · [Project website](https://muhammedemireren.github.io/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/)

The final research video is available on the project website. [Watch the final submission](https://muhammedemireren.github.io/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/#video)

The video opens with a plate moved 10 cm. Nominal VLA replay still carries the bowl to the original location, and fresh OpenVLA-OFT reaches the step limit. The video then shows how the controller adapts the saved demonstration by detecting the manipulation phase, sampling corrections on selected axes, and scoring clearance with a 2.5D height map.

| Time | Demonstration |
| --- | --- |
| 0:00 | Both VLA baselines on a shifted plate |
| 0:36 | Live phase detection, action masks, 2.5D height maps, and MPPI rollouts |
| 1:26 | Task 3, bowl moved 5 cm. MPPI adjusts the pickup and succeeds in 129 steps. |
| 2:11 | Task 9, plate moved 10 cm along negative world X. MPPI adjusts transport and placement and succeeds in 125 steps. |
| 2:56 | Matched examples from each of the nine supported tasks |
| 3:40 | Results on 108 matched scenes, runtime, and limitations |
| 4:30 | Gripper and bowl trajectories over the height maps |

The [shorter Task 3 and Task 9 video](media/cs449-demo-task3-task9.mp4) focuses on the method and the two full demonstrations. [English captions](media/cs449-demo-task3-task9.vtt)

## Read the results

Phase-adaptive MPPI succeeds on **106 of 108** selected 5–10 cm shifts. Fresh OpenVLA-OFT succeeds on **78 of 108**, and nominal replay on **9 of 108**. The [evaluation notes](evaluation_results.md) explain case selection, the provisional Task 5 data, the tuned Task 7 reruns, and the two remaining failures. The [experiment explorer](https://muhammedemireren.github.io/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/explorer/) also includes the 15–20 cm benchmark and controller ablations.

See [phase integration](phase_integration.md) for how reference alignment and masks adapt to changing pickup and placement geometry. The drawer task illustrates the geometric limit of a top-height grid, and all reported controller trials use simulator geometry and contact observations.
