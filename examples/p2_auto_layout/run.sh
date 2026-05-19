#!/usr/bin/env bash
# CerebrasHLO P2 automatic layout selection end-to-end orchestrator.
#
# A composed feed-forward block — y = gelu(x @ W1) @ W2, M = 64 rows — with
# *no* layout flag (DESIGN.md §10, §17.2):
#   1. cerebras-hlo-opt --xern-to-fabric  : Xern MLIR -> Fabric IR
#   2. cerebras-hlo-translate             : Fabric IR -> composed CSL
#   3. cslc driver                        : CSL -> artifact   [cs_sdk VM]
#   4. CerebrasHLO runtime                : run + verify      [cs_sdk VM]
#
# The front door auto-selects the layout from the problem dimensions: a
# 64-row composed graph is row-replicated across T = 4 PE bands (16 rows per
# band) — no `--row-tiles` flag. (A smaller graph, e.g. p2_ffn at M=16, stays
# single-PE; `--row-tiles` / `--gemm-grid` override the auto choice.)
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN_MLIR="examples/p2_auto_layout/ffn64.xern.mlir"
FABRIC_MLIR="examples/p2_auto_layout/ffn64.fabric.mlir"
CSL_DIR="examples/p2_auto_layout/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[p2-auto] step 1/4: Xern MLIR -> Fabric IR (--xern-to-fabric, auto layout)"
"${OPT}" --xern-to-fabric "${REPO}/${XERN_MLIR}" -o "${REPO}/${FABRIC_MLIR}"
echo "[p2-auto]   layout chosen:"
grep -o 'shard\[[0-9]*, 1\]' "${REPO}/${FABRIC_MLIR}" | sort -u | sed 's/^/[p2-auto]     /' || true

echo "[p2-auto] step 2/4: Fabric IR -> composed CSL"
"${TRANSLATE}" "${REPO}/${FABRIC_MLIR}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')
PFLAG=""
[ -n "${PARAMS}" ] && PFLAG="--params ${PARAMS}"

echo "[p2-auto] step 3/4: compile CSL  params=${PARAMS:-<none>}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  ${PFLAG} --channels 1"

echo "[p2-auto] step 4/4: run + verify"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_row_tiled/run_row_tiled.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[p2-auto] done."
