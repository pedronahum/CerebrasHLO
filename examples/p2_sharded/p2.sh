#!/usr/bin/env bash
# CerebrasHLO P2 SDY-ingestion end-to-end orchestrator.
#
# A *sharded* XERN matmul, end to end (DESIGN.md §10, §12):
#   1. cerebras-hlo-opt --xern-to-fabric : Xern MLIR -> Fabric IR        [host]
#   2. cerebras-hlo-translate            : Fabric IR -> CSL              [host]
#   3. cslc driver                       : CSL -> compiled artifact      [cs_sdk VM]
#   4. CerebrasHLO runtime               : run on the simulator + verify [cs_sdk VM]
#
# The input dump (a `xernc lower --stop-after=manual-computation` dump) keeps
# the full SDY sharding: an `sdy.mesh` op and a `model`-axis tensor-parallel
# shard of the weight. SDY ingestion classifies that shard, records it as
# `xern.sharding_intent`, and leaves the dtensors unsharded — Cerebras scales
# by weight streaming + data parallelism, not by transcribing a device mesh
# into a within-wafer layout. The lowered program is therefore the same gemm
# as the unsharded p2_matmul, and runs identically.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPT="${REPO}/build/bin/cerebras-hlo-opt"
TRANSLATE="${REPO}/build/bin/cerebras-hlo-translate"
XERN_MLIR="examples/p2_sharded/sharded_matmul.xern.mlir"
FABRIC_MLIR="examples/p2_sharded/sharded_matmul.fabric.mlir"
CSL_DIR="examples/p2_sharded/csl"

echo "[p2-sharded] repo=${REPO}"

echo "[p2-sharded] step 1/4: Xern MLIR (+SDY) -> Fabric IR (--xern-to-fabric)"
"${OPT}" --xern-to-fabric "${REPO}/${XERN_MLIR}" -o "${REPO}/${FABRIC_MLIR}"
echo "[p2-sharded]   recorded sharding intent:"
grep -o 'xern.sharding_intent = \[[^]]*\]' "${REPO}/${FABRIC_MLIR}" || true

echo "[p2-sharded] step 2/4: Fabric IR -> CSL (cerebras-hlo-translate)"
"${TRANSLATE}" "${REPO}/${FABRIC_MLIR}" -o "${REPO}/${CSL_DIR}"

echo "[p2-sharded] step 3/4: compile CSL (cslc driver)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${CSL_DIR}' --top layout.csl --out out \
  --arch wse3 --fabric-dims 8,3 --fabric-offsets 4,1 --channels 1"

echo "[p2-sharded] step 4/4: run + verify (CerebrasHLO runtime)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p1_gemm/run_p1_gemm.py \
  --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json'"

echo "[p2-sharded] done."
