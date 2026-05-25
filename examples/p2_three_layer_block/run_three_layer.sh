#!/usr/bin/env bash
# CerebrasHLO THREE transformer blocks stacked into ONE slice-3 dispatch.
#
# 17 chain stages + 1 leading pre-norm prefix — exercises the 24-stage
# chain cap (bumped from 16 for this demo). Each layer is the same
# pre-norm-attn + residual + pre-norm-FFN + residual pattern as
# transformer_block / two_layer_block; an inter-layer urmsnorm folds
# the boundary into the chain.
#
#   bash examples/p2_three_layer_block/run_three_layer.sh        # bf16
#   bash examples/p2_three_layer_block/run_three_layer.sh f32    # f32 (won't fit)
#
# At M=64 D=64 H=64 P=4 in f32 mode the chain blows the per-PE SRAM
# budget (B_all + D_all alone = ~34 KB at 17 stages). bf16+A+C+Bbuf
# halves all that and fits — a real "deeper model unlocked by bf16
# storage" demo.
set -euo pipefail

MODE=${1:-bf16}
case "${MODE}" in
  f32)  NAME=three_layer;       OUT=csl ;;
  bf16) NAME=three_layer_bf16;  OUT=csl_bf16 ;;
  *) echo "unknown mode: ${MODE}" >&2; exit 2 ;;
esac

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN="examples/p2_three_layer_block/${NAME}.xern.mlir"
FABRIC="examples/p2_three_layer_block/${NAME}.fabric.mlir"
CSL_DIR="examples/p2_three_layer_block/${OUT}"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[3-layer] step 1/4: Xern -> Fabric IR (gemm-grid=4)"
"${OPT}" --xern-to-fabric="gemm-grid=4" "${REPO}/${XERN}" -o "${REPO}/${FABRIC}"

echo "[3-layer] step 2/4: Fabric -> slice-3 CSL (--prefer-distributed)"
rm -rf "${REPO}/${CSL_DIR}"
"${TRANSLATE}" --prefer-distributed "${REPO}/${FABRIC}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[3-layer] step 3/4: compile CSL  num_stages=$(get "['num_stages']")"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} --params ${PARAMS} --channels 1"

echo "[3-layer] step 4/4: simulate + parity"
rm -f sim_stats.json
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_spatial_distributed/run_distributed_generic.py \
  --artifact '${CSL_DIR}/out' --manifest '${MANIFEST}'"
python3 -c "import json;d=json.load(open('sim_stats.json'));print(f\"[3-layer] cycles: {d['cycle_count']}\")"
