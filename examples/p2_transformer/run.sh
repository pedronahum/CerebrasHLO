#!/usr/bin/env bash
# CerebrasHLO P2 multi-op end-to-end orchestrator.
#
# A multi-operation XERN program, end to end (DESIGN.md §10, §12.6):
#   1. cerebras-hlo-opt --xern-to-fabric : Xern MLIR -> N-rectangle Fabric IR
#   2. cerebras-hlo-translate            : Fabric IR -> composed CSL
#   3. cslc driver                       : CSL -> compiled artifact   [cs_sdk VM]
#   4. CerebrasHLO runtime               : run on the simulator + verify
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN_MLIR="examples/p2_transformer/transformer_layer.xern.mlir"
FABRIC_MLIR="examples/p2_transformer/transformer_layer.fabric.mlir"
CSL_DIR="examples/p2_transformer/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[transformer] step 1/4: Xern MLIR -> Fabric IR (--xern-to-fabric)"
"${OPT}" --xern-to-fabric "${REPO}/${XERN_MLIR}" -o "${REPO}/${FABRIC_MLIR}"

echo "[transformer] step 2/4: Fabric IR -> composed CSL"
"${TRANSLATE}" "${REPO}/${FABRIC_MLIR}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')
PFLAG=""
[ -n "${PARAMS}" ] && PFLAG="--params ${PARAMS}"

echo "[transformer] step 3/4: compile CSL  params=${PARAMS:-<none>}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  ${PFLAG} --channels 1"

echo "[transformer] step 4/4: run + verify"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_transformer/run_transformer.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[transformer] done."
