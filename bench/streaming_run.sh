#!/usr/bin/env bash
# Generic per-stage B-streaming wrapper. Takes an existing slice-3 CSL
# directory (produced by cerebras-hlo-translate --prefer-distributed),
# appends streaming:1 to its cslc_params, recompiles, and runs the
# generic runner — which detects streaming:1 in the manifest and
# switches to a per-stage h2d + launch loop.
#
#   bench/streaming_run.sh <CSL_DIR>
#
# Example:
#   bench/streaming_run.sh examples/p2_transformer_block/csl_bf16
set -euo pipefail

CSL_DIR=$1
VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

python3 - <<PY
import json
m = json.load(open("${MANIFEST}"))
p = m["cslc_params"]
if "streaming" not in p:
    m["cslc_params"] = p + ",streaming:1"
json.dump(m, open("${MANIFEST}", "w"), indent=2)
PY

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[streaming] recompiling with streaming:1"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} --params ${PARAMS} --channels 1"

echo "[streaming] simulate + parity"
rm -f sim_stats.json
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_spatial_distributed/run_distributed_generic.py \
  --artifact '${CSL_DIR}/out' --manifest '${MANIFEST}'"
python3 -c "import json;d=json.load(open('sim_stats.json'));print(f\"[streaming] sim cycles: {d['cycle_count']}\")"
