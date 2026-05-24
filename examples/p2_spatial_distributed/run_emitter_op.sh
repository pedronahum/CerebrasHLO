#!/usr/bin/env bash
# Slice 3 emitter end-to-end, parametric on the consumer kind.
# Usage: run_emitter_op.sh <kind>   where <kind> in {add, gelu, mul, sub, div}.
# Picks the matching examples/p2_spatial_then_<kind>/ xern.mlir as input.
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "usage: $0 <add|gelu|mul|sub|div>" >&2
  exit 2
fi
KIND="$1"

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN="examples/p2_spatial_then_${KIND}/spatial_then_${KIND}.xern.mlir"
FABRIC="examples/p2_spatial_distributed/from_emitter_${KIND}.fabric.mlir"
CSL_DIR="examples/p2_spatial_distributed/csl_emitter_${KIND}"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

[ -f "${REPO}/${XERN}" ] || { echo "missing ${XERN}"; exit 2; }

echo "[dist-${KIND}] step 1/4: Xern MLIR -> Fabric IR"
"${OPT}" --xern-to-fabric "${REPO}/${XERN}" -o "${REPO}/${FABRIC}"

echo "[dist-${KIND}] step 2/4: Fabric IR -> slice-3 CSL (--prefer-distributed)"
rm -rf "${REPO}/${CSL_DIR}"
"${TRANSLATE}" --prefer-distributed "${REPO}/${FABRIC}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[dist-${KIND}] step 3/4: compile CSL  params=${PARAMS}  dims=${FDIMS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  --params ${PARAMS} --channels 1"

echo "[dist-${KIND}] step 4/4: run + verify"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_spatial_distributed/run_distributed_generic.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"
echo "[dist-${KIND}] done."
