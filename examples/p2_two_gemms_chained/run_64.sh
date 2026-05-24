#!/usr/bin/env bash
# CerebrasHLO chained gemms at M=K=N=64 (slice 2b.3 chained scale-up).
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN="examples/p2_two_gemms_chained/chained_64.xern.mlir"
FABRIC="examples/p2_two_gemms_chained/chained_64.fabric.mlir"
CSL_DIR="examples/p2_two_gemms_chained/csl_64"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[chained-64] step 1/4: Xern MLIR -> Fabric IR (auto gemm-grid)"
"${OPT}" --xern-to-fabric "${REPO}/${XERN}" -o "${REPO}/${FABRIC}"

echo "[chained-64] step 2/4: Fabric IR -> chained CSL"
rm -rf "${REPO}/${CSL_DIR}"
"${TRANSLATE}" "${REPO}/${FABRIC}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[chained-64] step 3/4: compile CSL  params=${PARAMS}  dims=${FDIMS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  --params ${PARAMS} --channels 1"

echo "[chained-64] step 4/4: run + verify  Y₂ = (A₁@B₁ + D₁)@B₂ + D₂  M=K=N=64"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_two_gemms_chained/run_chained.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[chained-64] done."
