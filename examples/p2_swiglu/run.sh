#!/usr/bin/env bash
# CerebrasHLO P2 SwiGLU end-to-end orchestrator.
#
# XERN's examples/43_fused_swiglu_smoke.xern — a `xat.fused_swiglu` dump —
# end to end (DESIGN.md §10, §12):
#   1. cerebras-hlo-opt --xern-to-fabric --index-sizes=...  : Xern MLIR -> Fabric IR
#   2. cerebras-hlo-translate                               : Fabric IR -> CSL
#   3. cslc driver                                          : CSL -> artifact   [cs_sdk VM]
#   4. CerebrasHLO runtime                                  : run + verify      [cs_sdk VM]
#
# `xat.fused_swiglu` lowers to the @swiglu kernel — a 4-operand fused SwiGLU
# feed-forward, Y = (silu(X@Wg) * (X@Wu)) @ Wd.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN_MLIR="examples/p2_swiglu/swiglu.xern.mlir"
FABRIC_MLIR="examples/p2_swiglu/swiglu.fabric.mlir"
CSL_DIR="examples/p2_swiglu/csl"
INDEX_SIZES="B=8,H=4,I=16,H_out=4"

echo "[p2-swiglu] step 1/4: Xern MLIR -> Fabric IR (--xern-to-fabric, index-sizes=${INDEX_SIZES})"
"${OPT}" "--xern-to-fabric=index-sizes=${INDEX_SIZES}" \
  "${REPO}/${XERN_MLIR}" -o "${REPO}/${FABRIC_MLIR}"

echo "[p2-swiglu] step 2/4: Fabric IR -> CSL (cerebras-hlo-translate)"
"${TRANSLATE}" "${REPO}/${FABRIC_MLIR}" -o "${REPO}/${CSL_DIR}"

echo "[p2-swiglu] step 3/4: compile CSL (cslc driver)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims 8,3 --fabric-offsets 4,1 --channels 1"

echo "[p2-swiglu] step 4/4: run + verify (CerebrasHLO runtime)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_swiglu/run_swiglu.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[p2-swiglu] done."
