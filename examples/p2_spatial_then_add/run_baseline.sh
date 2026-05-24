#!/usr/bin/env bash
# CerebrasHLO P2 spatial-then-add — single-PE-per-op baseline (DESIGN.md
# §17.5). Forces --gemm-grid=1 so the gemm stays on one PE; the add stays
# on one PE; routes between them via the existing generic graph composer
# (emitGraphPipeline). Head-to-head with run.sh tells us what slice 2's
# spatial lowering actually buys in cycles on the same M=K=N=64 problem.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN="examples/p2_spatial_then_add/spatial_then_add.xern.mlir"
FABRIC="examples/p2_spatial_then_add/spatial_then_add.baseline.fabric.mlir"
CSL_DIR="examples/p2_spatial_then_add/csl_baseline"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[baseline] step 1/4: Xern MLIR -> Fabric IR (--gemm-grid=1, --row-tiles=1 → true single-PE-per-op)"
"${OPT}" --xern-to-fabric='gemm-grid=1 row-tiles=1' "${REPO}/${XERN}" -o "${REPO}/${FABRIC}"

echo "[baseline] step 2/4: Fabric IR -> single-PE composed CSL (emitGraphPipeline)"
rm -rf "${REPO}/${CSL_DIR}"
"${TRANSLATE}" "${REPO}/${FABRIC}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')
PFLAG=""
[ -n "${PARAMS}" ] && PFLAG="--params ${PARAMS}"

echo "[baseline] step 3/4: compile CSL  params=${PARAMS:-<none>}  dims=${FDIMS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  ${PFLAG} --channels 1"

echo "[baseline] step 4/4: run + verify (Y = A@B + D, single-PE-per-op)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_spatial_then_add/run_baseline.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[baseline] done."
