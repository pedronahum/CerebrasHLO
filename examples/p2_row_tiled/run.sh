#!/usr/bin/env bash
# CerebrasHLO P2 row-replicated composed graph end-to-end orchestrator.
#
# A composed feed-forward block — y = gelu(x @ W1) @ W2 — row-replicated
# across T PE bands (DESIGN.md §10, §17.5):
#   1. cerebras-hlo-opt --xern-to-fabric='row-tiles=4'  : Xern MLIR -> Fabric IR
#   2. cerebras-hlo-translate                           : Fabric IR -> composed CSL
#   3. cslc driver                                      : CSL -> artifact   [cs_sdk VM]
#   4. CerebrasHLO runtime                              : run + verify      [cs_sdk VM]
#
# `--row-tiles=4` gives every activation a `shard [4,1]` layout; the §17
# composer spreads the gemm -> gelu -> gemm chain across 4 independent PE
# bands, each running it on M/4 rows. Weights are replicated onto every band,
# intermediates stay on-fabric within a band (batch parallelism). The unary
# @gelu stage takes the generic graph composer.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN_MLIR="examples/p2_row_tiled/ffn_block.xern.mlir"
FABRIC_MLIR="examples/p2_row_tiled/ffn_block.fabric.mlir"
CSL_DIR="examples/p2_row_tiled/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[p2-rowtile] step 1/4: Xern MLIR -> Fabric IR (--xern-to-fabric, row-tiles=4)"
"${OPT}" "--xern-to-fabric=row-tiles=4" \
  "${REPO}/${XERN_MLIR}" -o "${REPO}/${FABRIC_MLIR}"

echo "[p2-rowtile] step 2/4: Fabric IR -> composed CSL"
"${TRANSLATE}" "${REPO}/${FABRIC_MLIR}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')
PFLAG=""
[ -n "${PARAMS}" ] && PFLAG="--params ${PARAMS}"

echo "[p2-rowtile] step 3/4: compile CSL  params=${PARAMS:-<none>}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  ${PFLAG} --channels 1"

echo "[p2-rowtile] step 4/4: run + verify"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_row_tiled/run_row_tiled.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[p2-rowtile] done."
