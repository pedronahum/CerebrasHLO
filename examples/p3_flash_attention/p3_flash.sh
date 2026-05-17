#!/usr/bin/env bash
# CerebrasHLO P3 on-fabric flash attention orchestrator.
#
# Key-tiled flash attention across a PxP rectangle, end to end
# (DESIGN.md §12, P3):
#   1. cerebras-hlo-translate : flash.mlir -> CSL (flash template)     [host]
#   2. cslc driver            : CSL -> compiled artifact               [cs_sdk VM]
#   3. CerebrasHLO runtime    : run on the simulator + verify parity   [cs_sdk VM]
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
CSL_DIR="examples/p3_flash_attention/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[p3] repo=${REPO}"

echo "[p3] step 1/3: Fabric IR -> CSL (cerebras-hlo-translate, flash template)"
"${TRANSLATE}" "${REPO}/examples/p3_flash_attention/flash.mlir" \
  -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[p3] step 2/3: compile CSL (cslc driver)  params=${PARAMS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  --params ${PARAMS} --channels 1"

echo "[p3] step 3/3: run + verify (CerebrasHLO runtime)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p3_flash_attention/run_p3_flash.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[p3] done."
