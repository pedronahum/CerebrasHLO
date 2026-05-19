#!/usr/bin/env bash
# CerebrasHLO P2 kernel-composition end-to-end orchestrator.
#
# A composite XERN kernel — ffn() calls proj_in() and proj_out() — end to end
# (DESIGN.md §10, §12.6):
#   1. cerebras-hlo-opt --xern-to-fabric : Xern MLIR -> N-rectangle Fabric IR
#   2. cerebras-hlo-translate            : Fabric IR -> composed CSL
#   3. cslc driver                       : CSL -> compiled artifact   [cs_sdk VM]
#   4. CerebrasHLO runtime               : run on the simulator + verify
#
# The dump carries `xern.call` ops. The front door inlines them — the callee
# bodies are spliced in — flattening the composite to one gemm -> gelu -> gemm
# graph, the same program p2_ffn compiles from a flat dump.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN_MLIR="examples/p2_call/ffn_compose.xern.mlir"
FABRIC_MLIR="examples/p2_call/ffn_compose.fabric.mlir"
CSL_DIR="examples/p2_call/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[p2-call] step 1/4: Xern MLIR -> Fabric IR (--xern-to-fabric, inlining xern.call)"
"${OPT}" --xern-to-fabric "${REPO}/${XERN_MLIR}" -o "${REPO}/${FABRIC_MLIR}"

echo "[p2-call] step 2/4: Fabric IR -> composed CSL"
"${TRANSLATE}" "${REPO}/${FABRIC_MLIR}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')
PFLAG=""
[ -n "${PARAMS}" ] && PFLAG="--params ${PARAMS}"

echo "[p2-call] step 3/4: compile CSL  params=${PARAMS:-<none>}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  ${PFLAG} --channels 1"

echo "[p2-call] step 4/4: run + verify"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_call/run_call.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[p2-call] done."
