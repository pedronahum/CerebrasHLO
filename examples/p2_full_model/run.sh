#!/usr/bin/env bash
# CerebrasHLO full-model milestone end-to-end orchestrator.
#
# A multi-layer pre-norm transformer, end to end (DESIGN.md §10, §18):
#   0. gen_model.py                       : emit the N-layer Xern MLIR dump
#   1. cerebras-hlo-opt --xern-to-fabric  : Xern MLIR -> 12N-rectangle Fabric IR
#   2. cerebras-hlo-translate             : Fabric IR -> composed CSL
#   3. cslc driver                        : CSL -> compiled artifact  [cs_sdk VM]
#   4. CerebrasHLO runtime                : run on the simulator + verify
#
# Layer count comes from $1 (default 2). The whole stack is one Fabric
# program — the graph composer places every op as its own PE rectangle.
set -euo pipefail

NLAYERS=${1:-3}
VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
DIR="examples/p2_full_model"
XERN_MLIR="${DIR}/full_model.xern.mlir"
FABRIC_MLIR="${DIR}/full_model.fabric.mlir"
CSL_DIR="${DIR}/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[full-model] step 0/4: generate ${NLAYERS}-layer Xern MLIR"
python3 "${REPO}/${DIR}/gen_model.py" "${NLAYERS}" > "${REPO}/${XERN_MLIR}"

echo "[full-model] step 1/4: Xern MLIR -> Fabric IR (--xern-to-fabric)"
"${OPT}" --xern-to-fabric "${REPO}/${XERN_MLIR}" -o "${REPO}/${FABRIC_MLIR}"

echo "[full-model] step 2/4: Fabric IR -> composed CSL"
"${TRANSLATE}" "${REPO}/${FABRIC_MLIR}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')
PFLAG=""
[ -n "${PARAMS}" ] && PFLAG="--params ${PARAMS}"

echo "[full-model] step 3/4: compile CSL  dims=${FDIMS}  params=${PARAMS:-<none>}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  ${PFLAG} --channels 1"

echo "[full-model] step 4/4: run + verify"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python ${DIR}/run_full_model.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[full-model] done."
