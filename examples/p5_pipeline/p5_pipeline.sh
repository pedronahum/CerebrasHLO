#!/usr/bin/env bash
# CerebrasHLO B-2 composed-pipeline orchestrator.
#
# A multi-rectangle Fabric program, composed by the emitter into one
# on-fabric program, end to end:
#   1. cerebras-hlo-translate : pipeline.mlir -> composed CSL          [host]
#   2. cslc driver            : CSL -> compiled artifact               [cs_sdk VM]
#   3. CerebrasHLO runtime    : run on the simulator + verify parity   [cs_sdk VM]
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
CSL_DIR="examples/p5_pipeline/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[b2] repo=${REPO}"

echo "[b2] step 1/3: Fabric IR -> composed CSL (cerebras-hlo-translate)"
"${TRANSLATE}" "${REPO}/examples/p5_pipeline/pipeline.mlir" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[b2] step 2/3: compile CSL (cslc driver)  params=${PARAMS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  --params ${PARAMS} --channels 1"

echo "[b2] step 3/3: run + verify (CerebrasHLO runtime)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p5_pipeline/run_p5_pipeline.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[b2] done."
