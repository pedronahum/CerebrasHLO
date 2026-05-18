#!/usr/bin/env bash
# CerebrasHLO on-fabric relayout orchestrator (DESIGN.md §17.5 step 5).
#
# A `dist -> relayout -> collect` Fabric program: the relayout re-shards X
# from the row-sharded `[T,1]` layout to the unsharded `[]` layout — an
# on-fabric gather along a 1xT PE strip.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
CSL_DIR="examples/p3_relayout/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[relayout] step 1/3: Fabric IR -> CSL"
"${TRANSLATE}" "${REPO}/examples/p3_relayout/relayout.mlir" \
  -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[relayout] step 2/3: compile CSL"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  --channels 1"

echo "[relayout] step 3/3: run + verify"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p3_relayout/run_relayout.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[relayout] done."
