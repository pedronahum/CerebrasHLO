#!/usr/bin/env bash
# CerebrasHLO chained 3-gemm chain (slice 2b.3 chained, task #28).
#
# Drives a three-block FFN-style chain through the front door:
#     Y3 = ((A1@B1 + D1) @ B2 + D2) @ B3 + D3
#
# layout_chained.csl is parametric in num_chained_blocks; the emitter
# (emitComposedSpatialChain) detects the 2N-rect / (2N-1)-relayout pattern
# and threads block_origins[] + consumers[] through the manifest. Inter-
# block routes alternate between two colours so adjacent routes don't
# collide on the shared column.

set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN="examples/p2_two_gemms_chained/chained_3.xern.mlir"
FABRIC="examples/p2_two_gemms_chained/chained_3.fabric.mlir"
CSL_DIR="examples/p2_two_gemms_chained/csl_3"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[chained-3] step 1/4: Xern MLIR -> Fabric IR (--gemm-grid=4)"
"${OPT}" --xern-to-fabric="gemm-grid=4" "${REPO}/${XERN}" -o "${REPO}/${FABRIC}"

echo "[chained-3] step 2/4: Fabric IR -> chained CSL (N=3)"
rm -rf "${REPO}/${CSL_DIR}"
"${TRANSLATE}" "${REPO}/${FABRIC}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[chained-3] step 3/4: compile CSL  params=${PARAMS}  dims=${FDIMS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  --params ${PARAMS} --channels 1"

echo "[chained-3] step 4/4: run + verify  Y3 = ((A1@B1+D1)@B2+D2)@B3+D3"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_two_gemms_chained/run_chained_3.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[chained-3] done."
