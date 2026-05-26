#!/usr/bin/env bash
# Generic per-region timing wrapper: takes an existing slice-3 CSL
# directory (output of cerebras-hlo-translate --prefer-distributed),
# appends enable_timing:1 to its cslc_params, recompiles + simulates,
# and prints a per-stage cycle decomposition via the generic runner's
# print_timing() helper.
#
# Usage:
#   bench/timing_run.sh <CSL_DIR>
#
# Example:
#   bench/timing_run.sh examples/p2_three_layer_block/csl_bf16
set -euo pipefail

CSL_DIR=$1
VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

# Append enable_timing:1 if it isn't there yet.
python3 - <<PY
import json
m = json.load(open("${MANIFEST}"))
p = m["cslc_params"]
if "enable_timing" not in p:
    m["cslc_params"] = p + ",enable_timing:1"
json.dump(m, open("${MANIFEST}", "w"), indent=2)
PY

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[timing-run] recompiling with enable_timing:1"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} --params ${PARAMS} --channels 1"

echo "[timing-run] simulate + decompose"
rm -f sim_stats.json
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_spatial_distributed/run_distributed_generic.py \
  --artifact '${CSL_DIR}/out' --manifest '${MANIFEST}'"
python3 -c "import json;d=json.load(open('sim_stats.json'));print(f\"[timing-run] sim cycles (whole run): {d['cycle_count']}\")"
