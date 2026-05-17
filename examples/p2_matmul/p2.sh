#!/usr/bin/env bash
# CerebrasHLO P2 end-to-end orchestrator.
#
# A XERN matmul, end to end (DESIGN.md §12, P2):
#   1. cerebras-hlo-opt --xern-to-fabric : Xern MLIR -> Fabric IR        [host]
#   2. cerebras-hlo-translate            : Fabric IR -> CSL              [host]
#   3. cslc driver                       : CSL -> compiled artifact      [cs_sdk VM]
#   4. CerebrasHLO runtime               : run on the simulator + verify [cs_sdk VM]
#
# Steps 2-4 reuse the P1 toolchain unchanged — P2 only adds the front door.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN_MLIR="examples/p2_matmul/matmul.xern.mlir"
FABRIC_MLIR="examples/p2_matmul/matmul.fabric.mlir"
CSL_DIR="examples/p2_matmul/csl"

echo "[p2] repo=${REPO}"

echo "[p2] step 1/4: Xern MLIR -> Fabric IR (--xern-to-fabric)"
"${OPT}" --xern-to-fabric "${REPO}/${XERN_MLIR}" -o "${REPO}/${FABRIC_MLIR}"

echo "[p2] step 2/4: Fabric IR -> CSL (cerebras-hlo-translate)"
"${TRANSLATE}" "${REPO}/${FABRIC_MLIR}" -o "${REPO}/${CSL_DIR}"

echo "[p2] step 3/4: compile CSL (cslc driver)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims 8,3 --fabric-offsets 4,1 --channels 1"

echo "[p2] step 4/4: run + verify (CerebrasHLO runtime)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p1_gemm/run_p1_gemm.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[p2] done."
