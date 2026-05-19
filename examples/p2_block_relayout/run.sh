#!/usr/bin/env bash
# CerebrasHLO 2-D on-fabric block relayout end-to-end orchestrator.
#
# A standalone fabric.relayout — a [64,64] tensor block-distributed over a
# 4x4 PE tile, gathered onto PE(0,0) entirely on-fabric (DESIGN.md §17.3 —
# 2-D spatial stages, slice 1):
#   1. cerebras-hlo-translate : Fabric IR -> CSL                      [host]
#   2. cslc driver            : CSL -> compiled artifact              [cs_sdk VM]
#   3. CerebrasHLO runtime    : run on the simulator + verify parity  [cs_sdk VM]
#
# The P*P PEs are chained in boustrophedon (snake) order; each forwards its
# accumulated blocks to the previous snake position, so PE(0,0) ends with the
# whole tensor. No host gather — the re-shard is genuine fabric routing.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
CSL_DIR="examples/p2_block_relayout/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[p2-blockrelayout] step 1/3: Fabric IR -> CSL (cerebras-hlo-translate)"
"${TRANSLATE}" "${REPO}/examples/p2_block_relayout/block_relayout.mlir" \
  -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[p2-blockrelayout] step 2/3: compile CSL (cslc driver)  dims=${FDIMS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} --channels 1"

echo "[p2-blockrelayout] step 3/3: run + verify (CerebrasHLO runtime)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_block_relayout/run_block_relayout.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[p2-blockrelayout] done."
