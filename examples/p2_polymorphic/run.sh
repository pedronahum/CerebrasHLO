#!/usr/bin/env bash
# CerebrasHLO P2 shape-polymorphic end-to-end orchestrator.
#
# A megatron-style FFN defined as shape-polymorphic XERN kernels — no concrete
# entry point, so the dump leaves every tensor index dynamic (-1). End to end
# (DESIGN.md §10, §12.6):
#   1. cerebras-hlo-opt --xern-to-fabric --index-sizes=...  : Xern MLIR -> Fabric IR
#   2. cerebras-hlo-translate                               : Fabric IR -> composed CSL
#   3. cslc driver                                          : CSL -> artifact   [cs_sdk VM]
#   4. CerebrasHLO runtime                                  : run + verify      [cs_sdk VM]
#
# A CSL kernel is fixed-size, so step 1 must monomorphise: `--index-sizes`
# binds each free index name to its deployment size. The `xern.call`s into
# column_parallel/row_parallel then inline to a concrete gemm->gelu->gemm graph.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN_MLIR="examples/p2_polymorphic/poly_ffn.xern.mlir"
FABRIC_MLIR="examples/p2_polymorphic/poly_ffn.fabric.mlir"
CSL_DIR="examples/p2_polymorphic/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"
INDEX_SIZES="Batch=4,Dim=4,Hidden=8"

echo "[p2-poly] step 1/4: Xern MLIR -> Fabric IR (--xern-to-fabric, index-sizes=${INDEX_SIZES})"
"${OPT}" "--xern-to-fabric=index-sizes=${INDEX_SIZES}" \
  "${REPO}/${XERN_MLIR}" -o "${REPO}/${FABRIC_MLIR}"

echo "[p2-poly] step 2/4: Fabric IR -> composed CSL"
"${TRANSLATE}" "${REPO}/${FABRIC_MLIR}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')
PFLAG=""
[ -n "${PARAMS}" ] && PFLAG="--params ${PARAMS}"

echo "[p2-poly] step 3/4: compile CSL  params=${PARAMS:-<none>}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  ${PFLAG} --channels 1"

echo "[p2-poly] step 4/4: run + verify"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_polymorphic/run_poly.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[p2-poly] done."
