#!/usr/bin/env bash
# CerebrasHLO row-tiled RMS-norm orchestrator.
#
# A `fabric.rect shape [T, 1]` GEMM, end to end: the row-tiled emitter splits
# the M dimension across a 1xT PE strip (DESIGN.md §12.6, tiling increment 1).
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
MLIR="examples/p3_tiled_rmsnorm/tiled_rmsnorm.mlir"
CSL_DIR="examples/p3_tiled_rmsnorm/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[tiled-rms] step 1/3: Fabric IR -> row-tiled CSL"
"${TRANSLATE}" "${REPO}/${MLIR}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[tiled-rms] step 2/3: compile CSL  params=${PARAMS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  --params ${PARAMS} --channels 1"

echo "[tiled-rms] step 3/3: run + verify"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p3_tiled_rmsnorm/run_tiled_rmsnorm.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[tiled-rms] done."
