# VLA recording, traces, and references

[`recording.py`](recording.py) uses the frozen OpenVLA-OFT worker to collect synchronized actions, states, camera observations, and replay reports. It retains both successful and failed attempts. [`benchmark.py`](benchmark.py) supports fresh-policy benchmark runs on shifted scenes.

[`trajectory.py`](trajectory.py) reads portable NumPy and JSON traces and checks that `T` actions align with `T+1` states. [`dataset.py`](dataset.py) imports and audits exported runs. [`references.py`](references.py) resolves an exact task, initialization, and seed from the registry. Strict references are the default, and Task 5's provisional reference requires explicit opt-in.

[Recorded data schema](../../../docs/architecture/recorded_data.md) · [Nominal dataset guide](../../../docs/setup/nominal_dataset.md) · [Colab notebooks](../../../notebooks/README.md)
