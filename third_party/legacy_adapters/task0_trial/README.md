# Simulator snapshot extension

[`state.py`](state.py) supplements the base LIBERO snapshot with sensor clocks, delay buffers, current readings, observation caches, and additional controller fields. Restoring those fields helps nominal replay resume from the same observation and control state as the original recording.

[Recorded runtime snapshots](../../../docs/architecture/recorded_data.md) · [Adapter provenance](../provenance.json)
