#!/usr/bin/env bash
# CerebrasHLO P2 megatron-FFN end-to-end orchestrator.
#
# XERN's examples/14_megatron_tp.xern — a Megatron tensor-parallel FFN —
# end to end (DESIGN.md §10, §12.6):
#   1. cerebras-hlo-opt --xern-to-fabric --index-sizes=...  : Xern MLIR -> Fabric IR
#   2. cerebras-hlo-translate                               : Fabric IR -> composed CSL
#   3. cslc driver                                          : CSL -> artifact   [cs_sdk VM]
#   4. CerebrasHLO runtime                                  : run + verify      [cs_sdk VM]
#
# This dump exercises every front-door capability at once: it is shape-
# polymorphic (--index-sizes binds the indices), call-structured (megatron_ffn
# calls column_parallel/row_parallel, inlined), SDY-sharded (W_col/W_row are
# model-axis sharded, classified and dropped), and batched (3-D [Batch,Seq,Dim]
# activations collapse to a 2-D gemm). It lowers to gemm -> gelu -> gemm.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN_MLIR="examples/p2_megatron/megatron_ffn.xern.mlir"
FABRIC_MLIR="examples/p2_megatron/megatron_ffn.fabric.mlir"
CSL_DIR="examples/p2_megatron/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"
INDEX_SIZES="Batch=2,Seq=4,Dim=8,Hidden=16"

echo "[p2-megatron] step 1/4: Xern MLIR -> Fabric IR (--xern-to-fabric, index-sizes=${INDEX_SIZES})"
"${OPT}" "--xern-to-fabric=index-sizes=${INDEX_SIZES}" \
  "${REPO}/${XERN_MLIR}" -o "${REPO}/${FABRIC_MLIR}"

echo "[p2-megatron] step 2/4: Fabric IR -> composed CSL"
"${TRANSLATE}" "${REPO}/${FABRIC_MLIR}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')
PFLAG=""
[ -n "${PARAMS}" ] && PFLAG="--params ${PARAMS}"

echo "[p2-megatron] step 3/4: compile CSL  params=${PARAMS:-<none>}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  ${PFLAG} --channels 1"

echo "[p2-megatron] step 4/4: run + verify"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_megatron/run_megatron.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[p2-megatron] done."
