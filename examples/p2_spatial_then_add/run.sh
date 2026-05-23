#!/usr/bin/env bash
# CerebrasHLO P2 spatial-then-add orchestrator (DESIGN.md §17.5 slice 2d).
#
# Drives the full pipeline end to end:
#   1. Xern MLIR -> slice-2a Fabric IR (--xern-to-fabric, auto-spatial)
#   2. Fabric IR -> slice-2c.3 CSL (--cerebras-hlo-translate dispatches
#      to emitComposedSpatialAdd, which stamps the sub-rect templates)
#   3. cslc compile
#   4. simulator run + verify against numpy
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN="examples/p2_spatial_then_add/spatial_then_add.xern.mlir"
FABRIC="examples/p2_spatial_then_add/spatial_then_add.fabric.mlir"
CSL_DIR="examples/p2_spatial_then_add/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[spatial-then-add] step 1/4: Xern MLIR -> Fabric IR (slice 2a)"
"${OPT}" --xern-to-fabric "${REPO}/${XERN}" -o "${REPO}/${FABRIC}"

echo "[spatial-then-add] step 2/4: Fabric IR -> composed CSL (slice 2d)"
rm -rf "${REPO}/${CSL_DIR}"
"${TRANSLATE}" "${REPO}/${FABRIC}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[spatial-then-add] step 3/4: compile CSL  params=${PARAMS}  dims=${FDIMS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  --params ${PARAMS} --channels 1"

echo "[spatial-then-add] step 4/4: run + verify (Y = A@B + D, on-fabric)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_spatial_then_add/run_spatial_then_add.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[spatial-then-add] done."
