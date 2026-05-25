#!/usr/bin/env bash
# Same 5-stage transformer block as transformer_block.xern.mlir, but
# the xern.tensor types are bf16. DESIGN.md §5.4 precision policy:
# inputs are rounded to bf16 on the host, output is narrowed to bf16
# for parity check, and the device computes in f32 throughout (bf16
# widens losslessly). Compile and cycle count identical to f32.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN="examples/p2_transformer_block/transformer_block_bf16.xern.mlir"
FABRIC="examples/p2_transformer_block/transformer_block_bf16.fabric.mlir"
CSL_DIR="examples/p2_transformer_block/csl_bf16"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[tx-bf16] step 1/4: Xern MLIR -> Fabric IR"
"${OPT}" --xern-to-fabric="gemm-grid=4" "${REPO}/${XERN}" -o "${REPO}/${FABRIC}"

echo "[tx-bf16] step 2/4: Fabric IR -> slice-3 CSL"
rm -rf "${REPO}/${CSL_DIR}"
"${TRANSLATE}" --prefer-distributed "${REPO}/${FABRIC}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[tx-bf16] host_dtype: $(get "['host_dtype']")"
echo "[tx-bf16] step 3/4: compile CSL"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  --params ${PARAMS} --channels 1"

echo "[tx-bf16] step 4/4: run + verify  (bf16 host-boundary policy)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_spatial_distributed/run_distributed_generic.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[tx-bf16] done."
