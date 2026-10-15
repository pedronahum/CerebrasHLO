# CerebrasHLO runtime

CerebrasHLO owns its runtime end to end — there is no Cerebras XLA/PjRt backend
(DESIGN.md §2).

- `cerebrashlo/cslc_driver.py` — compiles CSL programs with the Cerebras `cslc`
  toolchain. Runs from the macOS host (shelling into the `cs_sdk` VM via
  `limactl`) or inside the VM directly. Caches place-and-route results, which
  are slow to produce. Retries a hung compile: `cslc` occasionally stops in
  `futex_wait` and never returns (about once an hour of compiling), so the
  driver watches the CPU time of the whole `cslc` process tree and, when it
  has not moved for 180 s (or the compile has run 2 hours), kills the tree
  and compiles again, at most twice more (exit 124 when every attempt hung).
  A compile that fails on its own is not retried. Each kill is printed on
  stderr and appended to `~/.cache/cerebrashlo/cslc_retries.log` (the macOS
  home, also from inside the VM). Settings: `--idle-timeout`, `--timeout`,
  `--retries`, or `CSLC_DRIVER_IDLE_TIMEOUT`, `CSLC_DRIVER_TIMEOUT`,
  `CSLC_DRIVER_RETRIES`, `CSLC_DRIVER_RETRY_LOG`. `cslc_driver.py watch --
  cslc ...` runs any command under the same watchdog.
  `test/cslc_driver_watchdog_test.sh` checks it with a fake `cslc` that hangs.
- `cerebrashlo/sdk_runtime.py` — `CerebrasRuntime`, a wrapper over the SDK's
  `SdkRuntime`: load, host↔device memcpy, RPC launch, collect. Importable only
  inside the VM under `cs_python` (it imports the SDK's `sdkruntimepybind`).
- `cerebrashlo/distribution.py` — SUMMA "cliff" tensor-distribution helpers.
  P0 glue; generalised into the Fabric dialect's `dtensor` type at P1
  (DESIGN.md §5.1).
