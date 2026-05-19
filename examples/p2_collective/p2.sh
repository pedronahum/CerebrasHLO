#!/usr/bin/env bash
# CerebrasHLO P2 collective-folding end-to-end orchestrator.
#
# A row-parallel matmul whose weight is FSDP-sharded — XERN inserts a
# `xern.collective` all-gather before the contraction. End to end:
#   1. cerebras-hlo-opt --xern-to-fabric : Xern MLIR -> Fabric IR        [host]
#   2. cerebras-hlo-translate            : Fabric IR -> CSL              [host]
#   3. cslc driver                       : CSL -> compiled artifact      [cs_sdk VM]
#   4. CerebrasHLO runtime               : run on the simulator + verify [cs_sdk VM]
#
# FSDP collectives are cross-system orchestration ops. CerebrasHLO compiles
# one wafer, where the weight is whole, so the front door folds the
# shape-preserving collective to identity — this lowers to the same gemm as
# p2_matmul and runs with the shared gemm runner.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN_MLIR="examples/p2_collective/row_parallel.xern.mlir"
FABRIC_MLIR="examples/p2_collective/row_parallel.fabric.mlir"
CSL_DIR="examples/p2_collective/csl"

echo "[p2-collective] repo=${REPO}"

echo "[p2-collective] step 1/4: Xern MLIR -> Fabric IR (--xern-to-fabric)"
"${OPT}" --xern-to-fabric "${REPO}/${XERN_MLIR}" -o "${REPO}/${FABRIC_MLIR}"

echo "[p2-collective] step 2/4: Fabric IR -> CSL (cerebras-hlo-translate)"
"${TRANSLATE}" "${REPO}/${FABRIC_MLIR}" -o "${REPO}/${CSL_DIR}"

echo "[p2-collective] step 3/4: compile CSL (cslc driver)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims 8,3 --fabric-offsets 4,1 --channels 1"

echo "[p2-collective] step 4/4: run + verify (CerebrasHLO runtime)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p1_gemm/run_p1_gemm.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[p2-collective] done."
