# CerebrasHLO

A standalone compiler and runtime that executes XERN programs on the Cerebras
Wafer-Scale Engine (WSE-2 / WSE-3).

See **[DESIGN.md](DESIGN.md)** for the full architecture, decision log, and
roadmap.

## Status

Phase **P0** — environment wiring + the runtime-first milestone. No compiler
code yet: P0 proves runtime correctness independently of any compiler code
(DESIGN.md §12).

## Layout

- `runtime/cerebrashlo/` — the CerebrasHLO runtime: the `cslc` toolchain driver
  and the SdkRuntime wrapper.
- `examples/p0_gemm/` — the P0 milestone: a stock SDK GEMM run end to end
  through the CerebrasHLO runtime.

## Running the P0 milestone

Requires the Cerebras SDK in the `cs_sdk` Lima VM (DESIGN.md §8):

```sh
examples/p0_gemm/p0.sh
```

This compiles the `gemm-collectives_2d` benchmark with the CerebrasHLO `cslc`
driver and runs it through the CerebrasHLO runtime, verifying the result
against a host NumPy reference.
