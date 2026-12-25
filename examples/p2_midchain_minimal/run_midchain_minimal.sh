#!/usr/bin/env bash
# Minimal mid-chain unary test: gemm+add -> URMSNORM -> gemm+add.
set -euo pipefail
VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN="examples/p2_midchain_minimal/midchain_minimal.xern.mlir"
FABRIC="examples/p2_midchain_minimal/midchain_minimal.fabric.mlir"
CSL_DIR="examples/p2_midchain_minimal/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"
"${OPT}" --xern-to-fabric="gemm-grid=4" "${REPO}/${XERN}" -o "${REPO}/${FABRIC}"
rm -rf "${REPO}/${CSL_DIR}"
"${TRANSLATE}" --prefer-distributed "${REPO}/${FABRIC}" -o "${REPO}/${CSL_DIR}"
get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  --params ${PARAMS} --channels 1"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_spatial_distributed/run_distributed_generic.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"
