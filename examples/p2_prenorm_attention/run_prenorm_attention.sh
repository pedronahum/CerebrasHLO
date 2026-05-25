#!/usr/bin/env bash
# Pre-norm attention block end-to-end (DESIGN.md §17.5 slice 3): one
# PxP block runs rmsnorm(X) -> Q @ Kᵀ -> softmax -> @ V -> + R as a
# 2-stage chain with a leading rmsnorm pre-op on A_tile. Five ops, one
# slice-3 dispatch, fully cliff-sharded — no gather/scatter/route.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN="examples/p2_prenorm_attention/prenorm_attention.xern.mlir"
FABRIC="examples/p2_prenorm_attention/prenorm_attention.fabric.mlir"
CSL_DIR="examples/p2_prenorm_attention/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[prenorm-attn] step 1/4: Xern MLIR -> Fabric IR (--gemm-grid=4)"
"${OPT}" --xern-to-fabric="gemm-grid=4" "${REPO}/${XERN}" -o "${REPO}/${FABRIC}"

echo "[prenorm-attn] step 2/4: Fabric IR -> slice-3 chained CSL (--prefer-distributed)"
rm -rf "${REPO}/${CSL_DIR}"
"${TRANSLATE}" --prefer-distributed "${REPO}/${FABRIC}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[prenorm-attn] step 3/4: compile CSL  params=${PARAMS}  dims=${FDIMS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  --params ${PARAMS} --channels 1"

echo "[prenorm-attn] step 4/4: run + verify  Y = softmax(rmsnorm(X)·Kᵀ)·V + R  (stays distributed)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_spatial_distributed/run_distributed_generic.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[prenorm-attn] done."
