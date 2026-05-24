#!/usr/bin/env bash
# CerebrasHLO chained gemms — emitter-driven (DESIGN.md §17.5 slice 2b.3
# chained).
#
# Drives the full pipeline through the front door:
#   1. Xern MLIR -> Fabric IR (--xern-to-fabric, gemm-grid=4 to force the
#      spatial path at M=K=N=16; in production autoGemmGrid handles this)
#   2. Fabric IR -> chained CSL (cerebras-hlo-translate dispatches to
#      emitComposedSpatialChain, which stamps layout_chained.csl plus the
#      sub-rect templates)
#   3. cslc compile
#   4. simulator run + verify against numpy
#
# `run_handbuilt.sh` exercises the same pipeline but with a hand-built
# CSL directory (no emitter); kept around as a fall-back diagnostic and
# to validate the CSL kernels independently of the MLIR plumbing.

set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN="examples/p2_two_gemms_chained/chained.xern.mlir"
FABRIC="examples/p2_two_gemms_chained/chained.fabric.mlir"
CSL_DIR="examples/p2_two_gemms_chained/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[chained] step 1/4: Xern MLIR -> Fabric IR (slice 2a + gemm-grid=4)"
"${OPT}" --xern-to-fabric="gemm-grid=4" "${REPO}/${XERN}" -o "${REPO}/${FABRIC}"

echo "[chained] step 2/4: Fabric IR -> chained CSL (slice 2b.3 chained)"
rm -rf "${REPO}/${CSL_DIR}"
"${TRANSLATE}" "${REPO}/${FABRIC}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[chained] step 3/4: compile CSL  params=${PARAMS}  dims=${FDIMS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  --params ${PARAMS} --channels 1"

echo "[chained] step 4/4: run + verify  Y₂ = (A₁@B₁ + D₁)@B₂ + D₂"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_two_gemms_chained/run_chained.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[chained] done."
