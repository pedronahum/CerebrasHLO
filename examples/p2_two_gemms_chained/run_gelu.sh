#!/usr/bin/env bash
# CerebrasHLO chained gemm₁ → gelu → gemm₂ → add (slice 2b.3 chained coverage).
# Exercises the inter_out streaming path on pe_consumer_gelu.csl. The
# emitter dispatch (emitComposedSpatialChain) consumes the same 4-rect /
# 3-relayout IR shape; only the consumer kinds differ (kind1=gelu, kind2=add).

set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN="examples/p2_two_gemms_chained/chained_gelu.xern.mlir"
FABRIC="examples/p2_two_gemms_chained/chained_gelu.fabric.mlir"
CSL_DIR="examples/p2_two_gemms_chained/csl_gelu"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[chained-gelu] step 1/4: Xern MLIR -> Fabric IR (--gemm-grid=4)"
"${OPT}" --xern-to-fabric="gemm-grid=4" "${REPO}/${XERN}" -o "${REPO}/${FABRIC}"

echo "[chained-gelu] step 2/4: Fabric IR -> chained CSL"
rm -rf "${REPO}/${CSL_DIR}"
"${TRANSLATE}" "${REPO}/${FABRIC}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[chained-gelu] step 3/4: compile CSL  params=${PARAMS}  dims=${FDIMS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  --params ${PARAMS} --channels 1"

echo "[chained-gelu] step 4/4: run + verify  Y₂ = gelu(A₁@B₁) @ B₂ + D₂"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_two_gemms_chained/run_chained_gelu.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[chained-gelu] done."
