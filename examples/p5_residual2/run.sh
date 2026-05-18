#!/usr/bin/env bash
# CerebrasHLO composed multi-stage residual pipeline orchestrator.
#
# y = x + f(x) with f a 2-stage sublayer chain — a multi-level route DAG. The
# emitter multicasts x past the sublayer PEs to the add and barriers the join.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
CSL_DIR="examples/p5_residual2/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[residual2] step 1/3: Fabric IR -> composed CSL"
"${TRANSLATE}" "${REPO}/examples/p5_residual2/residual2_pipeline.mlir" \
  -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[residual2] step 2/3: compile CSL  params=${PARAMS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  --params ${PARAMS} --channels 1"

echo "[residual2] step 3/3: run + verify"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p5_residual2/run_residual2.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[residual2] done."
