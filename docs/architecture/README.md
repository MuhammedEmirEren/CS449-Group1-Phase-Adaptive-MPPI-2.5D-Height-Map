# Architecture

The data flow is: installed LIBERO task/reset -> frozen OFT -> nominal cache;
current scene -> FSM and height map -> MPPI candidates -> isolated simulation ->
one real action -> new scene. One evaluator compares all methods on frozen cases.
The [shared contracts](contracts.md) prevent unit/frame/timing mismatches between
these components. The work-package READMEs own detailed implementation plans.


See [the saved-data inventory](recorded_data.md) for the concrete nominal archive and its downstream consumers.
The [height-map contract](heightmaps.md) defines map layers, queries and clearance features.
The [case and variant contract](variants.md) defines `reset_case`, variant families and validity checks.
The [paired evaluation contract](evaluation.md) defines `evaluate`, the method interface and the ledger.
