#!/usr/bin/env bash
# CerebrasHLO P2 spatial-via-composer orchestrator (DESIGN.md §17.5 slice 2b.2).
#
# Flows a standalone matmul through the slice-2a front door + the new
# composer dispatch in lib/Emit/CslEmitter.cpp:emitComposedSpatial — which
# emits the 6-file sub-rect SUMMA template (layout, pe, filler, and the 3-
# file vendor fork of <collectives_2d>) rather than the SDK's 2-file kernel.
# Computationally equivalent to examples/p3_gemm; the value is validating
# the multi-file emission infrastructure that slice 2b/2c builds on.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN="examples/p2_spatial_via_composer/spatial_via_composer.xern.mlir"
FABRIC="examples/p2_spatial_via_composer/spatial_via_composer.fabric.mlir"
CSL_DIR="examples/p2_spatial_via_composer/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[spatial-composer] step 1/4: Xern MLIR -> Fabric IR (--xern-to-fabric, auto-spatial)"
"${OPT}" --xern-to-fabric "${REPO}/${XERN}" -o "${REPO}/${FABRIC}"

echo "[spatial-composer] step 2/4: Fabric IR -> composed CSL (subrect SUMMA template)"
rm -rf "${REPO}/${CSL_DIR}"
"${TRANSLATE}" "${REPO}/${FABRIC}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[spatial-composer] step 3/4: compile CSL (cslc driver)  params=${PARAMS}  dims=${FDIMS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  --params ${PARAMS} --channels 1"

echo "[spatial-composer] step 4/4: run + verify (reuses run_p3_gemm.py — same A/B/C exports)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p3_gemm/run_p3_gemm.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[spatial-composer] done."
