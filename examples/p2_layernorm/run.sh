#!/usr/bin/env bash
# CerebrasHLO P2 layernorm end-to-end orchestrator.
#
# XERN's examples/40_layernorm_smoke.xern — a `xat.layernorm_reduce` dump —
# end to end (DESIGN.md §10, §12):
#   1. cerebras-hlo-opt --xern-to-fabric --index-sizes=...  : Xern MLIR -> Fabric IR
#   2. cerebras-hlo-translate                               : Fabric IR -> CSL
#   3. cslc driver                                          : CSL -> artifact   [cs_sdk VM]
#   4. CerebrasHLO runtime                                  : run + verify      [cs_sdk VM]
#
# `xat.layernorm_reduce` lowers to the @layernorm kernel (a 3-operand norm —
# X, gamma, beta). The norm is per-row, so the 3-D [BatchHeads,Seq,FeatureDim]
# activation collapses to a 2-D [rows,FeatureDim] norm.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN_MLIR="examples/p2_layernorm/layernorm.xern.mlir"
FABRIC_MLIR="examples/p2_layernorm/layernorm.fabric.mlir"
CSL_DIR="examples/p2_layernorm/csl"
INDEX_SIZES="BatchHeads=2,Seq=4,FeatureDim=8"

echo "[p2-ln] step 1/4: Xern MLIR -> Fabric IR (--xern-to-fabric, index-sizes=${INDEX_SIZES})"
"${OPT}" "--xern-to-fabric=index-sizes=${INDEX_SIZES}" \
  "${REPO}/${XERN_MLIR}" -o "${REPO}/${FABRIC_MLIR}"

echo "[p2-ln] step 2/4: Fabric IR -> CSL (cerebras-hlo-translate)"
"${TRANSLATE}" "${REPO}/${FABRIC_MLIR}" -o "${REPO}/${CSL_DIR}"

echo "[p2-ln] step 3/4: compile CSL (cslc driver)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims 8,3 --fabric-offsets 4,1 --channels 1"

echo "[p2-ln] step 4/4: run + verify (CerebrasHLO runtime)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_layernorm/run_layernorm.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[p2-ln] done."
