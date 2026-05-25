#!/usr/bin/env bash
# Full transformer block in ONE slice-3 dispatch (DESIGN.md §17.5).
# Pre-norm attention + pre-norm FFN fused as a 5-stage chain with a
# leading rmsnorm pre-op and a mid-chain unary rmsnorm — no gather,
# no scatter, the whole block stays cliff-sharded.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN="examples/p2_transformer_block/transformer_block.xern.mlir"
FABRIC="examples/p2_transformer_block/transformer_block.fabric.mlir"
CSL_DIR="examples/p2_transformer_block/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[tx-block] step 1/4: Xern MLIR -> Fabric IR (--gemm-grid=4)"
"${OPT}" --xern-to-fabric="gemm-grid=4" "${REPO}/${XERN}" -o "${REPO}/${FABRIC}"

echo "[tx-block] step 2/4: Fabric IR -> slice-3 chained CSL (--prefer-distributed)"
rm -rf "${REPO}/${CSL_DIR}"
"${TRANSLATE}" --prefer-distributed "${REPO}/${FABRIC}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[tx-block] step 3/4: compile CSL  params=${PARAMS}  dims=${FDIMS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  --params ${PARAMS} --channels 1"

echo "[tx-block] step 4/4: run + verify  Y = preFFN(preAttn(X) + R1) + R2  (stays distributed)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_spatial_distributed/run_distributed_generic.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[tx-block] done."
