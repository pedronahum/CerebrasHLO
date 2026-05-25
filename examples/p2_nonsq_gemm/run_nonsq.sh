#!/usr/bin/env bash
# Non-square single-stage gemm + post-op via the slice-3 stays-distributed
# emitter (DESIGN.md §17.5 slice 3). Demonstrates the M != K != N axis:
# the kernel uses Kt and Nt as independent params throughout SUMMA /
# compute / post-op, so the emitter just relaxes its shape validation.
#
# Usage:
#   examples/p2_nonsq_gemm/run_nonsq.sh expand   # (M=64, K=64, N=256) + add
#   examples/p2_nonsq_gemm/run_nonsq.sh proj     # (M=64, K=256, N=64) + add
#   examples/p2_nonsq_gemm/run_nonsq.sh gelu     # (M=64, K=64, N=256) + gelu
#   examples/p2_nonsq_gemm/run_nonsq.sh rms      # (M=64, K=64, N=128) + rmsnorm
#   examples/p2_nonsq_gemm/run_nonsq.sh bf16     # (M=64, K=64, N=256) + add, bf16
set -euo pipefail

WHICH=${1:-expand}
case "${WHICH}" in
  expand) NAME=nonsq_gemm;       OUT=csl ;;
  proj)   NAME=nonsq_proj;       OUT=csl_proj ;;
  gelu)   NAME=nonsq_gelu;       OUT=csl_gelu ;;
  rms)    NAME=nonsq_rmsnorm;    OUT=csl_rms ;;
  bf16)   NAME=nonsq_gemm_bf16;  OUT=csl_bf16 ;;
  *) echo "unknown: ${WHICH}" >&2; exit 2 ;;
esac

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN="examples/p2_nonsq_gemm/${NAME}.xern.mlir"
FABRIC="examples/p2_nonsq_gemm/${NAME}.fabric.mlir"
CSL_DIR="examples/p2_nonsq_gemm/${OUT}"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"

echo "[nonsq] step 1/4: Xern MLIR -> Fabric IR (${WHICH})"
"${OPT}" --xern-to-fabric="gemm-grid=4" "${REPO}/${XERN}" -o "${REPO}/${FABRIC}"

echo "[nonsq] step 2/4: Fabric IR -> slice-3 CSL"
rm -rf "${REPO}/${CSL_DIR}"
"${TRANSLATE}" --prefer-distributed "${REPO}/${FABRIC}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[nonsq] step 3/4: compile CSL  params=${PARAMS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} --params ${PARAMS} --channels 1"

echo "[nonsq] step 4/4: simulate + parity"
rm -f sim_stats.json
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_spatial_distributed/run_distributed_generic.py \
  --artifact '${CSL_DIR}/out' --manifest '${MANIFEST}'"
python3 -c "import json;d=json.load(open('sim_stats.json'));print(f\"[nonsq] cycles: {d['cycle_count']}\")"
