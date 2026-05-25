#!/usr/bin/env bash
# CerebrasHLO P2 Megatron-FFN end-to-end through slice-3 stays-distributed.
#
# Same XERN dump as run.sh (examples/14_megatron_tp.xern), but at a problem
# size where the FFN expand-project pair gets two spatial gemms instead of
# two single-PE rects, AND with `--prefer-distributed` so the slice-3 chain
# emitter fuses both gemms into ONE P×P dispatch (gelu → passthrough),
# keeping the 4D-wide intermediate cliff-sharded between stages.
#
# Per-stage shapes at INDEX_SIZES=(Batch=4, Seq=16, Dim=64, Hidden=256):
#   stage 0: (M=64, K=64,  N=256) + gelu
#   stage 1: (M=64, K=256, N=64)  + passthrough (the gemm is the chain's
#                                   own output; no consumer rect)
#
# The "passthrough" stage is a trailing [P,P] gemm whose fabric.collect
# lives inside the gemm rect itself — no [1,1] consumer rect is needed.
# post_op_<i> for that stage is 0 (no-op).
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN_MLIR="examples/p2_megatron/megatron_ffn.xern.mlir"
FABRIC_MLIR="examples/p2_megatron/megatron_ffn_slice3.fabric.mlir"
CSL_DIR="examples/p2_megatron/csl_slice3"
MANIFEST="${REPO}/${CSL_DIR}/manifest.json"
INDEX_SIZES="Batch=4,Seq=16,Dim=64,Hidden=256"

echo "[p2-megatron-s3] step 1/4: Xern -> Fabric IR (index-sizes=${INDEX_SIZES}, gemm-grid=4)"
"${OPT}" "--xern-to-fabric=index-sizes=${INDEX_SIZES},gemm-grid=4" \
  "${REPO}/${XERN_MLIR}" -o "${REPO}/${FABRIC_MLIR}"

echo "[p2-megatron-s3] step 2/4: Fabric -> slice-3 CSL (--prefer-distributed)"
rm -rf "${REPO}/${CSL_DIR}"
"${TRANSLATE}" --prefer-distributed "${REPO}/${FABRIC_MLIR}" -o "${REPO}/${CSL_DIR}"

get() { python3 -c "import json;print(json.load(open('${MANIFEST}'))${1})"; }
PARAMS=$(get "['cslc_params']")
FDIMS=$(get "['fabric_dims']" | tr -d '[] ')
FOFF=$(get "['fabric_offsets']" | tr -d '[] ')

echo "[p2-megatron-s3] step 3/4: compile CSL"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FDIMS} --fabric-offsets ${FOFF} --params ${PARAMS} --channels 1"

echo "[p2-megatron-s3] step 4/4: simulate + parity"
rm -f sim_stats.json
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_spatial_distributed/run_distributed_generic.py \
  --artifact '${CSL_DIR}/out' --manifest '${MANIFEST}'"
python3 -c "import json;d=json.load(open('sim_stats.json'));print(f\"[p2-megatron-s3] cycles: {d['cycle_count']}\")"
