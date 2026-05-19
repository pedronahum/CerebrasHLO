#!/usr/bin/env bash
# CerebrasHLO P2 4-D attention end-to-end orchestrator.
#
# XERN's examples/01_attention.xern — a 4-D attention dump — end to end
# (DESIGN.md §10, §12):
#   1. cerebras-hlo-opt --xern-to-fabric --index-sizes=...  : Xern MLIR -> Fabric IR
#   2. cerebras-hlo-translate                               : Fabric IR -> CSL
#   3. cslc driver                                          : CSL -> artifact   [cs_sdk VM]
#   4. CerebrasHLO runtime                                  : run + verify      [cs_sdk VM]
#
# The forward kernel is the decomposed attention triple on 4-D
# [Batch,Seq,Heads,HeadDim] tensors. Attention is independent per
# (batch x head); the host transposes Q/K/V to [Batch,Heads,Seq,HeadDim] so
# (Batch x Heads) is a contiguous batch, then it is the stage-1b batched
# strip — T = Batch*Heads PEs.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN_MLIR="examples/p2_fused_attention/attention4d.xern.mlir"
FABRIC_MLIR="examples/p2_fused_attention/attention4d.fabric.mlir"
CSL_DIR="examples/p2_fused_attention/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"
INDEX_SIZES="Batch=2,Time=8,Heads=2,HeadDim=4,KeyTime=8"

echo "[p2-attn4d] step 1/4: Xern MLIR -> Fabric IR (--xern-to-fabric, index-sizes=${INDEX_SIZES})"
"${OPT}" "--xern-to-fabric=index-sizes=${INDEX_SIZES}" \
  "${REPO}/${XERN_MLIR}" -o "${REPO}/${FABRIC_MLIR}"

echo "[p2-attn4d] step 2/4: Fabric IR -> CSL (cerebras-hlo-translate)"
"${TRANSLATE}" "${REPO}/${FABRIC_MLIR}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[p2-attn4d] step 3/4: compile CSL  params=${PARAMS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  --params ${PARAMS} --channels 1"

echo "[p2-attn4d] step 4/4: run + verify (CerebrasHLO runtime)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_fused_attention/run_fused_attention.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[p2-attn4d] done."
