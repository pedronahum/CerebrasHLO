#!/usr/bin/env bash
# CerebrasHLO P2 three-gemms-in-parallel (DESIGN.md §17.5 slice 2b.3 K=3).
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN="examples/p2_three_gemms_parallel/three_gemms.xern.mlir"
FABRIC="examples/p2_three_gemms_parallel/three_gemms.fabric.mlir"
CSL_DIR="examples/p2_three_gemms_parallel/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[3-gemms] step 1/4: Xern MLIR -> Fabric IR (slice 2a)"
"${OPT}" --xern-to-fabric "${REPO}/${XERN}" -o "${REPO}/${FABRIC}"

echo "[3-gemms] step 2/4: Fabric IR -> composed CSL (slice 2b.3 K=3)"
rm -rf "${REPO}/${CSL_DIR}"
"${TRANSLATE}" "${REPO}/${FABRIC}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[3-gemms] step 3/4: compile CSL  dims=${FDIMS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  --params ${PARAMS} --channels 1"

echo "[3-gemms] step 4/4: run + verify"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_three_gemms_parallel/run_three_gemms.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[3-gemms] done."
