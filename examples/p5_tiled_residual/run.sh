#!/usr/bin/env bash
# CerebrasHLO row-replicated composed residual orchestrator (DESIGN.md §17.5
# step 5).
#
# A uniformly `shard [T,1]` residual diamond (y = x + f(x)). The generic
# graph composer reads the layout and row-replicates its boustrophedon
# placement across T PE bands — each band runs the whole diamond on M/T rows.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
CSL_DIR="examples/p5_tiled_residual/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[tiled-res] step 1/3: Fabric IR -> composed CSL"
"${TRANSLATE}" "${REPO}/examples/p5_tiled_residual/tiled_residual.mlir" \
  -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')
# the generic graph composer emits all dimensions as literals — no cslc params.

echo "[tiled-res] step 2/3: compile CSL"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  --channels 1"

echo "[tiled-res] step 3/3: run + verify"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p5_tiled_residual/run_tiled_residual.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[tiled-res] done."
