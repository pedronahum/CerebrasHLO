#!/usr/bin/env bash
# Dev loop for the on-fabric flash attention kernel template.
# Compiles kernels/flash_attention/ directly and runs the dev harness.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
CSL_DIR="kernels/flash_attention"

echo "[flash-dev] compile (P=4, Tqp=16, Tkp=16, D=32)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims 11,6 --fabric-offsets 4,1 \
  --params P:4,Tqp:16,Tkp:16,D:32 --channels 1 --force"

echo "[flash-dev] run + verify"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p3_flash_attention/dev_run.py \
  --artifact '${CSL_DIR}/out'"
