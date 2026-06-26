# Inputs

Toyv2 uses no external raw dataset. The deterministic finite reference population is generated automatically at `inputs/generated/toy_reference.parquet` and is verified by SHA-256 plus reference identity during each run.

Do not manually edit files in `inputs/generated/`. A changed reference hash invalidates the run evidence gate.
