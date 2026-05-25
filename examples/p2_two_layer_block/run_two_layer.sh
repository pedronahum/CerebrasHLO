#!/usr/bin/env bash
# Two transformer blocks stacked into ONE slice-3 dispatch
# (cap-16 chain, mid-chain unary rmsnorms between each (attn,FFN)
# half-block AND between the two blocks).
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN="examples/p2_two_layer_block/two_layer.xern.mlir"
FABRIC="examples/p2_two_layer_block/two_layer.fabric.mlir"
CSL_DIR="examples/p2_two_layer_block/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[2-layer] step 1/4: Xern MLIR -> Fabric IR"
"${OPT}" --xern-to-fabric="gemm-grid=4" "${REPO}/${XERN}" -o "${REPO}/${FABRIC}"

echo "[2-layer] step 2/4: Fabric IR -> slice-3 CSL"
rm -rf "${REPO}/${CSL_DIR}"
"${TRANSLATE}" --prefer-distributed "${REPO}/${FABRIC}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[2-layer] num_stages: $(get "['num_stages']")  pre_op: $(get "['pre_op']")"
echo "[2-layer] step 3/4: compile CSL  dims=${FDIMS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  --params ${PARAMS} --channels 1"

echo "[2-layer] step 4/4: run + verify  Y = block2(block1(X))  (one slice-3 dispatch)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_spatial_distributed/run_distributed_generic.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[2-layer] done."
