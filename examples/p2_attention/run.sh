#!/usr/bin/env bash
# CerebrasHLO P2 xat-attention end-to-end orchestrator.
#
# XERN's examples/44_attention_smoke.xern — a real attention dump — end to end
# (DESIGN.md §10, §12):
#   1. cerebras-hlo-opt --xern-to-fabric --index-sizes=...  : Xern MLIR -> Fabric IR
#   2. cerebras-hlo-translate                               : Fabric IR -> CSL
#   3. cslc driver                                          : CSL -> artifact   [cs_sdk VM]
#   4. CerebrasHLO runtime                                  : run + verify      [cs_sdk VM]
#
# Attention arrives as the `xat` dialect (xat-decompose runs before the
# interception point): a `xat.quantize` KV-cache quantize plus a
# `xat.qk_contract -> xat.softmax_reduce -> xat.sv_contract` triple. The front
# door folds the quantize and fuses the triple into the @attention kernel.
# BatchHeads is bound to 1 so the 3-D tensors collapse to 2-D attention.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN_MLIR="examples/p2_attention/attention.xern.mlir"
FABRIC_MLIR="examples/p2_attention/attention.fabric.mlir"
CSL_DIR="examples/p2_attention/csl"
INDEX_SIZES="BatchHeads=1,Seq=8,KeySeq=8,HeadDim=4"

echo "[p2-attn] step 1/4: Xern MLIR -> Fabric IR (--xern-to-fabric, index-sizes=${INDEX_SIZES})"
"${OPT}" "--xern-to-fabric=index-sizes=${INDEX_SIZES}" \
  "${REPO}/${XERN_MLIR}" -o "${REPO}/${FABRIC_MLIR}"

echo "[p2-attn] step 2/4: Fabric IR -> CSL (cerebras-hlo-translate)"
"${TRANSLATE}" "${REPO}/${FABRIC_MLIR}" -o "${REPO}/${CSL_DIR}"

echo "[p2-attn] step 3/4: compile CSL (cslc driver)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims 8,3 --fabric-offsets 4,1 --channels 1"

echo "[p2-attn] step 4/4: run + verify (CerebrasHLO runtime)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_attention/run_attention.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[p2-attn] done."
