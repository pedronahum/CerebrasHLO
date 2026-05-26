#!/usr/bin/env bash
# Per-region timing for the 1-layer transformer block. Same pipeline
# as run_transformer_block.sh but with enable_timing:1 appended to
# cslc_params — the kernel writes 74 cycle stamps into timer_buf, the
# runner reads them back and prints a decomposition.
#
# Usage:
#   bash examples/p2_transformer_block/run_timing.sh        # f32
#   bash examples/p2_transformer_block/run_timing.sh bf16   # bf16+A+C+Bbuf
#
# The simulator's total cycle count and the per-region rollup should
# add up: TOTAL = Setup + sum(stage k SUMMA + Post-op) +
#                 sum(Promote -> stage k>0) + Final narrow + unblock.
set -euo pipefail

MODE=${1:-f32}
VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"

case "${MODE}" in
  f32)   XERN_BASE=transformer_block;       CSL_DIR=examples/p2_transformer_block/csl_timing ;;
  bf16)  XERN_BASE=transformer_block_bf16;  CSL_DIR=examples/p2_transformer_block/csl_timing_bf16 ;;
  *) echo "unknown mode: ${MODE}" >&2; exit 2 ;;
esac

XERN="examples/p2_transformer_block/${XERN_BASE}.xern.mlir"
FABRIC="examples/p2_transformer_block/${XERN_BASE}_timing.fabric.mlir"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[timing] step 1/4: Xern -> Fabric (gemm-grid=4)"
"${OPT}" --xern-to-fabric="gemm-grid=4" "${REPO}/${XERN}" -o "${REPO}/${FABRIC}"

echo "[timing] step 2/4: Fabric -> slice-3 CSL"
rm -rf "${REPO}/${CSL_DIR}"
"${TRANSLATE}" --prefer-distributed "${REPO}/${FABRIC}" -o "${REPO}/${CSL_DIR}"

# Append enable_timing:1 to cslc_params (in-place edit of the manifest)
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

echo "[timing] step 3/4: compile CSL  enable_timing=1"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} --params ${PARAMS} --channels 1"

echo "[timing] step 4/4: simulate + parity + decompose"
rm -f sim_stats.json
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_spatial_distributed/run_distributed_generic.py \
  --artifact '${CSL_DIR}/out' --manifest '${MANIFEST}'"
python3 -c "import json;d=json.load(open('sim_stats.json'));print(f\"[timing] sim cycles (whole run): {d['cycle_count']}\")"
