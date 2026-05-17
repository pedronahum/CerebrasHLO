#!/usr/bin/env bash
# CerebrasHLO P0 milestone orchestrator.
#
# Compiles the stock SDK GEMM (gemm-collectives_2d) with the CerebrasHLO cslc
# driver, then runs it end to end through the CerebrasHLO runtime — both steps
# on the cs_sdk Lima VM (DESIGN.md §8, §12 P0).
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
CSL_DIR="examples/p0_gemm/csl"
ARTIFACT="${CSL_DIR}/out"

echo "[p0] repo = ${REPO}"
echo "[p0] vm   = ${VM}"

echo "[p0] === step 1/2: compile (CerebrasHLO cslc driver) ==="
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims 11,6 --fabric-offsets 4,1 \
  --params P:4,Mt:14,Kt:14,Nt:14 --channels 1"

echo "[p0] === step 2/2: run + verify (CerebrasHLO runtime) ==="
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p0_gemm/run_p0_gemm.py \
  --artifact '${ARTIFACT}'"

echo "[p0] done."
