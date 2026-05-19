#!/usr/bin/env bash
# CerebrasHLO 2-D on-fabric block scatter end-to-end orchestrator.
#
# A standalone fabric.relayout — a [64,64] tensor resident on PE(0,0),
# scattered block by block onto a 4x4 PE tile entirely on-fabric (DESIGN.md
# §17.3 — 2-D spatial stages, slice 1b):
#   1. cerebras-hlo-translate : Fabric IR -> CSL                      [host]
#   2. cslc driver            : CSL -> compiled artifact              [cs_sdk VM]
#   3. CerebrasHLO runtime    : run on the simulator + verify parity  [cs_sdk VM]
#
# PE(0,0) streams the blocks along a boustrophedon (snake) chain; each PE
# keeps its own block and forwards the rest. No host scatter — the re-shard
# is genuine fabric routing (the mirror of p2_block_relayout's gather).
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
CSL_DIR="examples/p2_block_scatter/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[p2-blockscatter] step 1/3: Fabric IR -> CSL (cerebras-hlo-translate)"
"${TRANSLATE}" "${REPO}/examples/p2_block_scatter/block_scatter.mlir" \
  -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[p2-blockscatter] step 2/3: compile CSL (cslc driver)  dims=${FDIMS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} --channels 1"

echo "[p2-blockscatter] step 3/3: run + verify (CerebrasHLO runtime)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_block_scatter/run_block_scatter.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[p2-blockscatter] done."
