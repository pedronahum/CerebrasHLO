#!/usr/bin/env bash
# Real-shape FFN (D × D × 4D expand + 4D × D project) as a TWO-stage
# slice-3 stays-distributed chain. Two gemms with different (Kt_<i>,
# Nt_<i>) per stage, plus gelu + add post-ops — one dispatch, one
# fabric, residual stays cliff-sharded between stages.
#
#   stage 0:  A(M,D)   @ B0(D, 4D)  -> C0(M, 4D);  Y0 = gelu(C0)
#   stage 1:  Y0(M,4D) @ B1(4D, D)  -> C1(M, D);   Y  = C1 + R
#
# At M=D=64, P=4: stage 0 is (Mt=16, Kt_0=16, Nt_0=64); stage 1 is
# (Mt=16, Kt_1=64, Nt_1=16). The kernel runs both in one dispatch
# using cur_Kt() / cur_Nt() and running B_off / D_off offsets.
#
#   examples/p2_ffn_nonsq/run_ffn.sh         # f32
#   examples/p2_ffn_nonsq/run_ffn.sh bf16    # bf16+A+C+Bbuf storage
set -euo pipefail

WHICH=${1:-f32}
case "${WHICH}" in
  f32)  NAME=ffn_nonsq;       OUT=csl ;;
  bf16) NAME=ffn_nonsq_bf16;  OUT=csl_bf16 ;;
  *) echo "unknown: ${WHICH}" >&2; exit 2 ;;
esac

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN="examples/p2_ffn_nonsq/${NAME}.xern.mlir"
FABRIC="examples/p2_ffn_nonsq/${NAME}.fabric.mlir"
CSL_DIR="examples/p2_ffn_nonsq/${OUT}"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[ffn] step 1/4: Xern MLIR -> Fabric IR (${WHICH})"
"${OPT}" --xern-to-fabric="gemm-grid=4" "${REPO}/${XERN}" -o "${REPO}/${FABRIC}"

echo "[ffn] step 2/4: Fabric IR -> slice-3 CSL"
rm -rf "${REPO}/${CSL_DIR}"
"${TRANSLATE}" --prefer-distributed "${REPO}/${FABRIC}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[ffn] step 3/4: compile CSL  params=${PARAMS:0:160}..."
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} --params ${PARAMS} --channels 1"

echo "[ffn] step 4/4: simulate + parity"
rm -f sim_stats.json
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_spatial_distributed/run_distributed_generic.py \
  --artifact '${CSL_DIR}/out' --manifest '${MANIFEST}'"
python3 -c "import json;d=json.load(open('sim_stats.json'));print(f\"[ffn] cycles: {d['cycle_count']}\")"
