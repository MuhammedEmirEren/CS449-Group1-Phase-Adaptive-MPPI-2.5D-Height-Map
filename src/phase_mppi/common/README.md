# Shared types

CaseKey and data validation must be stable across cache, benchmark and controller logs. Keep this module independent of GPU/simulator imports. Future immutable WorldState and PhaseOutput types should follow docs/architecture/contracts.md; no fake controller implementation belongs here.
