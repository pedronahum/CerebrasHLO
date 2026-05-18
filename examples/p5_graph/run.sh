#!/usr/bin/env bash
# CerebrasHLO generic graph-composed pipeline orchestrator.
#
# An arbitrary route DAG (two stacked residual blocks) composed by the generic
# graph composer — rect i on PE i, one color per fabric.route.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
CSL_DIR="examples/p5_graph/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[graph] step 1/3: Fabric IR -> composed CSL"
"${TRANSLATE}" "${REPO}/examples/p5_graph/graph_pipeline.mlir" \
  -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')
# the generic composer emits all dimensions as literals — no cslc params.
PFLAG=""
[ -n "${PARAMS}" ] && PFLAG="--params ${PARAMS}"

echo "[graph] step 2/3: compile CSL"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  ${PFLAG} --channels 1"

echo "[graph] step 3/3: run + verify"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p5_graph/run_graph.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[graph] done."
