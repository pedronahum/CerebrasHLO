#!/usr/bin/env bash
# CerebrasHLO P1 vertical-slice orchestrator.
#
# Fabric IR -> CSL -> WSE, end to end (DESIGN.md §12, P1):
#   1. cerebras-hlo-translate : gemm.mlir (Fabric IR) -> CSL source   [host]
#   2. cslc driver            : CSL -> compiled artifact              [cs_sdk VM]
#   3. CerebrasHLO runtime    : run on the simulator + verify parity  [cs_sdk VM]
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TRANSLATE="${REPO}/build/tools/cerebras-hlo-translate/cerebras-hlo-translate"
MLIR="examples/p1_gemm/gemm.mlir"
CSL_DIR="examples/p1_gemm/csl"

echo "[p1] repo = ${REPO}"

echo "[p1] === step 1/3: Fabric IR -> CSL (cerebras-hlo-translate) ==="
"${TRANSLATE}" "${REPO}/${MLIR}" -o "${REPO}/${CSL_DIR}"

echo "[p1] === step 2/3: compile CSL (CerebrasHLO cslc driver) ==="
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims 8,3 --fabric-offsets 4,1 --channels 1"

echo "[p1] === step 3/3: run + verify (CerebrasHLO runtime) ==="
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p1_gemm/run_p1_gemm.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[p1] done."
