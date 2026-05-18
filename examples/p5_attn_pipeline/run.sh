#!/usr/bin/env bash
# CerebrasHLO composed attention -> rmsnorm pipeline orchestrator.
#
# A 2-rectangle Fabric program (@attention -> @rmsnorm), composed by the
# emitter into one on-fabric program, end to end.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
CSL_DIR="examples/p5_attn_pipeline/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[attn-pipe] step 1/3: Fabric IR -> composed CSL"
"${TRANSLATE}" "${REPO}/examples/p5_attn_pipeline/attn_pipeline.mlir" \
  -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[attn-pipe] step 2/3: compile CSL  params=${PARAMS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  --params ${PARAMS} --channels 1"

echo "[attn-pipe] step 3/3: run + verify"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p5_attn_pipeline/run_attn_pipeline.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[attn-pipe] done."
