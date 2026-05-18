#!/usr/bin/env bash
# Dev loop for the on-fabric 2-kernel pipeline (gemm -> rmsnorm).
# Compiles kernels/pipeline/ directly and runs the dev harness.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
CSL_DIR="kernels/pipeline"

echo "[pipeline-dev] compile (M=16, K=16, N=16; 2x1 grid)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims 11,3 --fabric-offsets 4,1 \
  --params M:16,K:16,N:16 --channels 1 --force"

echo "[pipeline-dev] run + verify"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p5_pipeline/dev_run.py \
  --artifact '${CSL_DIR}/out'"
