# CerebrasHLO runtime

CerebrasHLO owns its runtime end to end — there is no Cerebras XLA/PjRt backend
(DESIGN.md §2).

- `cerebrashlo/cslc_driver.py` — compiles CSL programs with the Cerebras `cslc`
  toolchain. Runs from the macOS host (shelling into the `cs_sdk` VM via
  `limactl`) or inside the VM directly. Caches place-and-route results, which
  are slow to produce.
- `cerebrashlo/sdk_runtime.py` — `CerebrasRuntime`, a wrapper over the SDK's
  `SdkRuntime`: load, host↔device memcpy, RPC launch, collect. Importable only
  inside the VM under `cs_python` (it imports the SDK's `sdkruntimepybind`).
- `cerebrashlo/distribution.py` — SUMMA "cliff" tensor-distribution helpers.
  P0 glue; generalised into the Fabric dialect's `dtensor` type at P1
  (DESIGN.md §5.1).
