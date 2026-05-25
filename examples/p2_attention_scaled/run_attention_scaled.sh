#!/usr/bin/env bash
# Attention with 1/sqrt(d) softmax pre-scale plumbed through
# xern.reduce {scale = ...} -> fabric.kernel @softmax {scale} ->
# slice-3 emitter -> softmax_scale_q10 in cslc_params.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN="examples/p2_attention_scaled/attention_scaled.xern.mlir"
FABRIC="examples/p2_attention_scaled/attention_scaled.fabric.mlir"
CSL_DIR="examples/p2_attention_scaled/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[scaled-attn] step 1/4: Xern MLIR -> Fabric IR"
"${OPT}" --xern-to-fabric="gemm-grid=4" "${REPO}/${XERN}" -o "${REPO}/${FABRIC}"

echo "[scaled-attn] step 2/4: Fabric IR -> slice-3 CSL"
rm -rf "${REPO}/${CSL_DIR}"
"${TRANSLATE}" --prefer-distributed "${REPO}/${FABRIC}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[scaled-attn] softmax_scale: $(get "['softmax_scale']")"
echo "[scaled-attn] step 3/4: compile CSL  params=${PARAMS}  dims=${FDIMS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  --params ${PARAMS} --channels 1"

echo "[scaled-attn] step 4/4: run + verify  Y = softmax(QK^T * 1/sqrt(d)) @ V + R"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_spatial_distributed/run_distributed_generic.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[scaled-attn] done."
