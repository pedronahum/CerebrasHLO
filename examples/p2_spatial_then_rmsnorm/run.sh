#!/usr/bin/env bash
# CerebrasHLO P2 spatial-then-rmsnorm orchestrator (DESIGN.md §17.5 slice 2d).
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN="examples/p2_spatial_then_rmsnorm/spatial_then_rmsnorm.xern.mlir"
FABRIC="examples/p2_spatial_then_rmsnorm/spatial_then_rmsnorm.fabric.mlir"
CSL_DIR="examples/p2_spatial_then_rmsnorm/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[rms] step 1/4: Xern MLIR -> Fabric IR (slice 2a)"
"${OPT}" --xern-to-fabric "${REPO}/${XERN}" -o "${REPO}/${FABRIC}"

echo "[rms] step 2/4: Fabric IR -> composed CSL (slice 2d)"
rm -rf "${REPO}/${CSL_DIR}"
"${TRANSLATE}" "${REPO}/${FABRIC}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[rms] step 3/4: compile CSL  params=${PARAMS}  dims=${FDIMS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  --params ${PARAMS} --channels 1"

echo "[rms] step 4/4: run + verify (Y = rmsnorm(A@B, gamma), on-fabric)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_spatial_then_rmsnorm/run_spatial_then_rmsnorm.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[rms] done."
