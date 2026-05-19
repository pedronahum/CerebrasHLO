#!/usr/bin/env bash
# CerebrasHLO P2 spatial-GEMM end-to-end orchestrator.
#
# A standalone 64x64 matmul from Xern MLIR, lowered to a *spatial* SUMMA GEMM
# (DESIGN.md §6, §10):
#   1. cerebras-hlo-opt --xern-to-fabric='gemm-grid=8'  : Xern MLIR -> Fabric IR
#   2. cerebras-hlo-translate                           : Fabric IR -> CSL
#   3. cslc driver                                      : CSL -> artifact   [cs_sdk VM]
#   4. CerebrasHLO runtime                              : run + verify      [cs_sdk VM]
#
# `--gemm-grid=8` makes the front door emit the matmul on an 8x8 PE rectangle
# running the SUMMA template — the SDK `gemm-collectives_2d` kernel — instead
# of a scalar single-PE kernel. 64 PEs, the host scatters A/B in SUMMA cliff
# order and gathers C the same way (the shared P3 spatial-GEMM runner).
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN_MLIR="examples/p2_spatial_gemm/spatial_matmul.xern.mlir"
FABRIC_MLIR="examples/p2_spatial_gemm/spatial_matmul.fabric.mlir"
CSL_DIR="examples/p2_spatial_gemm/csl"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[p2-sgemm] step 1/4: Xern MLIR -> Fabric IR (--xern-to-fabric, gemm-grid=8)"
"${OPT}" "--xern-to-fabric=gemm-grid=8" \
  "${REPO}/${XERN_MLIR}" -o "${REPO}/${FABRIC_MLIR}"

echo "[p2-sgemm] step 2/4: Fabric IR -> CSL (cerebras-hlo-translate)"
"${TRANSLATE}" "${REPO}/${FABRIC_MLIR}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[p2-sgemm] step 3/4: compile CSL (cslc driver)  params=${PARAMS}  dims=${FDIMS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} \
  --params ${PARAMS} --channels 1"

echo "[p2-sgemm] step 4/4: run + verify (CerebrasHLO runtime)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p3_gemm/run_p3_gemm.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[p2-sgemm] done."
