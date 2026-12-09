# Phase-adaptive manipulation package

| Module | Responsibility |
| --- | --- |
| [`common`](common/README.md) | Shared case, action, and recorded-data contracts |
| [`vla`](vla/README.md) | Frozen policy recording, trace loading, and reference lookup |
| [`environment`](environment/README.md) | LIBERO resets, shifted scenes, and simulator state archives |
| [`phases`](phases/README.md) | Live phase detection, reference alignment, and action masks |
| [`heightmaps`](heightmaps/README.md) | Collision-geometry rasterization and footprint clearance |
| [`controllers`](controllers/README.md) | MPPI sampling, candidate rollouts, and cost evaluation |
| [`evaluation`](evaluation/README.md) | Matched trial execution, inspection, and ledgers |

The [architecture guide](../../docs/architecture/README.md) shows how live geometry and nominal references feed the control loop.
