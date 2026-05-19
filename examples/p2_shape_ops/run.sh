#!/usr/bin/env bash
# CerebrasHLO shape-ops end-to-end orchestrator.
#
# A graph exercising xern.reshape, xern.broadcast and xern.transpose, end to
# end (DESIGN.md §10):
#   1. cerebras-hlo-opt --xern-to-fabric : Xern MLIR -> 5-rectangle Fabric IR
#   2. cerebras-hlo-translate            : Fabric IR -> composed CSL
#   3. cslc driver                       : CSL -> compiled artifact  [cs_sdk VM]
#   4. CerebrasHLO runtime               : run on the simulator + verify
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
DIR="examples/p2_shape_ops"
XERN_MLIR="${DIR}/shape_ops.xern.mlir"
FABRIC_MLIR="${DIR}/shape_ops.fabric.mlir"
CSL_DIR="${DIR}/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[shape-ops] step 1/4: Xern MLIR -> Fabric IR (--xern-to-fabric)"
"${OPT}" --xern-to-fabric "${REPO}/${XERN_MLIR}" -o "${REPO}/${FABRIC_MLIR}"

echo "[shape-ops] step 2/4: Fabric IR -> composed CSL"
"${TRANSLATE}" "${REPO}/${FABRIC_MLIR}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')
PFLAG=""
[ -n "${PARAMS}" ] && PFLAG="--params ${PARAMS}"

echo "[shape-ops] step 3/4: compile CSL  dims=${FDIMS}  params=${PARAMS:-<none>}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  ${PFLAG} --channels 1"

echo "[shape-ops] step 4/4: run + verify"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python ${DIR}/run_shape_ops.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[shape-ops] done."
