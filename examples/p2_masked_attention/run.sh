#!/usr/bin/env bash
# CerebrasHLO P2 masked-attention end-to-end orchestrator.
#
# A `xat.fused_attention_masked` dump (mask_pattern = "causal") end to end
# (DESIGN.md §10, §12):
#   1. cerebras-hlo-opt --xern-to-fabric : Xern MLIR -> Fabric IR        [host]
#   2. cerebras-hlo-translate            : Fabric IR -> CSL              [host]
#   3. cslc driver                       : CSL -> compiled artifact      [cs_sdk VM]
#   4. CerebrasHLO runtime                : run on the simulator + verify [cs_sdk VM]
#
# The front door collapses xat.fused_attention_masked to the @attention
# kernel with a `causal` flag — scores where key index > query index are
# masked, so each query attends only to keys at or before its position.
# Hand-written (concrete shapes) — a real xernc masked-attention dump carries
# dynamic dims; the xat.fused_attention_masked op form mirrors a real dump.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN_MLIR="examples/p2_masked_attention/masked_attention.xern.mlir"
FABRIC_MLIR="examples/p2_masked_attention/masked_attention.fabric.mlir"
CSL_DIR="examples/p2_masked_attention/csl"

echo "[p2-mask] step 1/4: Xern MLIR -> Fabric IR (--xern-to-fabric)"
"${OPT}" --xern-to-fabric "${REPO}/${XERN_MLIR}" -o "${REPO}/${FABRIC_MLIR}"

echo "[p2-mask] step 2/4: Fabric IR -> CSL (cerebras-hlo-translate)"
"${TRANSLATE}" "${REPO}/${FABRIC_MLIR}" -o "${REPO}/${CSL_DIR}"

echo "[p2-mask] step 3/4: compile CSL (cslc driver)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims 8,3 --fabric-offsets 4,1 --channels 1"

echo "[p2-mask] step 4/4: run + verify (CerebrasHLO runtime)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_masked_attention/run_masked_attention.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[p2-mask] done."
