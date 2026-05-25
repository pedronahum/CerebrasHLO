#!/usr/bin/env bash
# Slice 3 multi-stage end-to-end through the front door — the same
# xern.mlir as examples/p2_two_gemms_chained, but with
# --prefer-distributed so the chained pattern routes through slice 3
# (no gather/scatter between stages).
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN="examples/p2_two_gemms_chained/chained.xern.mlir"
FABRIC="examples/p2_spatial_distributed/from_chained.fabric.mlir"
CSL_DIR="examples/p2_spatial_distributed/csl_emitter_chained"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[dist-chain] step 1/4: Xern MLIR -> Fabric IR (--gemm-grid=4)"
"${OPT}" --xern-to-fabric="gemm-grid=4" "${REPO}/${XERN}" -o "${REPO}/${FABRIC}"

echo "[dist-chain] step 2/4: Fabric IR -> slice-3 multi-stage CSL"
rm -rf "${REPO}/${CSL_DIR}"
"${TRANSLATE}" --prefer-distributed "${REPO}/${FABRIC}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[dist-chain] step 3/4: compile CSL  params=${PARAMS}  dims=${FDIMS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  --params ${PARAMS} --channels 1"

echo "[dist-chain] step 4/4: run + verify  Y = (A@B0+D0)@B1+D1  (stays distributed)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_spatial_distributed/run_distributed_generic.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[dist-chain] done."
