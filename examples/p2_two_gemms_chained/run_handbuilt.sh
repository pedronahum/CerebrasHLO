#!/usr/bin/env bash
# CerebrasHLO chained gemms (DESIGN.md §17.5 slice 2b.3 chained).
#
# Hand-built end-to-end test for the chained kernel infrastructure
# (layout_chained.csl + pe.csl scatter FSM + runtime route reset +
# pe_consumer_add.csl inter_out streaming). The emitter dispatch
# (emitComposedSpatialChain) lands as a follow-up; this script proves
# the CSL side works before wiring it through MLIR.

set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SRC="${REPO}/kernels/spatial_gemm_subrect"
WORK="${REPO}/examples/p2_two_gemms_chained/csl"

P=4
Mt=4
Kt=4
Nt=4
Cb1=1
Rb1=0
W=$((Cb1 + P + 1))         # snake-0 west neighbour + block + margin
H=$((Rb1 + 2 * P + 2))     # block 1 + gap + block 2 + margin
Cb2=${Cb1}
Rb2=$((Rb1 + P + 1))
CONS1_X=$((Cb1 - 1))
CONS1_Y=${Rb1}
CONS2_X=${Cb1}
CONS2_Y=$((Rb1 + P))

PARAMS="W:${W},H:${H},Cb1:${Cb1},Rb1:${Rb1},P:${P},Mt:${Mt},Kt:${Kt},Nt:${Nt},consumer1_kind:1,consumer2_kind:1"
FABRIC_DIMS="$((W + 7)),$((H + 2))"
FABRIC_OFFSETS="4,1"

echo "[chained] (W,H)=(${W},${H})  block1@(${Cb1},${Rb1})  block2@(${Cb2},${Rb2})"
echo "[chained] consumer1@(${CONS1_X},${CONS1_Y})  consumer2@(${CONS2_X},${CONS2_Y})"
echo "[chained] cslc params=${PARAMS}"

rm -rf "${WORK}"
mkdir -p "${WORK}/collectives_2d_subrect"
cp "${SRC}/layout_chained.csl" "${WORK}/layout.csl"
cp "${SRC}/pe.csl" "${SRC}/filler.csl" "${SRC}/my_broadcast.csl" "${WORK}/"
cp "${SRC}/pe_consumer.csl" "${SRC}/pe_consumer_add.csl" \
   "${SRC}/pe_consumer_gelu.csl" "${WORK}/"
cp "${SRC}/collectives_2d_subrect/params.csl" \
   "${SRC}/collectives_2d_subrect/pe.csl" \
   "${SRC}/collectives_2d_subrect/ctrl_wavelet.csl" \
   "${WORK}/collectives_2d_subrect/"

cat >"${WORK}/manifest.json" <<EOF
{
  "kernel": "spatial_gemm_chained",
  "launch": "main",
  "P": ${P},
  "Mt": ${Mt}, "Kt": ${Kt}, "Nt": ${Nt},
  "block1_origin": [${Cb1}, ${Rb1}],
  "block2_origin": [${Cb2}, ${Rb2}],
  "consumer1": [${CONS1_X}, ${CONS1_Y}],
  "consumer2": [${CONS2_X}, ${CONS2_Y}],
  "fabric_dims": [${FABRIC_DIMS//,/, }],
  "fabric_offsets": [${FABRIC_OFFSETS//,/, }]
}
EOF

echo "[chained] step 1/2: compile CSL (cslc dims=${FABRIC_DIMS})"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${WORK}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FABRIC_DIMS} --fabric-offsets ${FABRIC_OFFSETS} \
  --params ${PARAMS} --channels 1"

echo "[chained] step 2/2: run + verify"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_two_gemms_chained/run_chained.py \
  --artifact '${WORK}/out' --manifest '${WORK}/manifest.json'"

echo "[chained] done."
