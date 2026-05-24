#!/usr/bin/env bash
# CerebrasHLO P3 sub-rect SUMMA + on-fabric route + downstream @add
# (DESIGN.md §17.5 slice 2c.3).
#
# A real composed program: a [P,P] spatial gemm feeds an adjacent [1,1]
# consumer running an element-wise add — no host shuttle between stages.
# Confirms that with slices 2b.1, 2b.2, 2c.1 and 2c.2 in place, an actual
# multi-rect composed graph runs end to end on the WSE-3 simulator.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SRC="${REPO}/kernels/spatial_gemm_subrect"
WORK="${REPO}/examples/p3_gemm_subrect/csl_compose"

P=4
Mt=4
Kt=4
Nt=4
Cb=1; Rb=0
W=$((Cb + P + 3))
H=$((Rb + P + 1))
CONSUMER_COL=0
CONSUMER_ROW=0
ROUTE_COLOR_ID=2

PARAMS="W:${W},H:${H},Cb:${Cb},Rb:${Rb},P:${P},Mt:${Mt},Kt:${Kt},Nt:${Nt},gather:1,route_out:1,route_color_id:${ROUTE_COLOR_ID},consumer_col:${CONSUMER_COL},consumer_row:${CONSUMER_ROW},consumer_kind:1"
FABRIC_DIMS="$((W + 7)),$((H + 2))"

echo "[p3-compose] SUMMA + on-fabric route -> @add(Y = C + D)"
echo "[p3-compose] params=${PARAMS}"

rm -rf "${WORK}"
mkdir -p "${WORK}/collectives_2d_subrect"
cp "${SRC}/layout.csl" "${SRC}/pe.csl" "${SRC}/filler.csl" \
   "${SRC}/pe_consumer.csl" "${SRC}/pe_consumer_add.csl" \
   "${SRC}/my_broadcast.csl" "${WORK}/"
cp "${SRC}/collectives_2d_subrect/params.csl" \
   "${SRC}/collectives_2d_subrect/pe.csl" \
   "${SRC}/collectives_2d_subrect/ctrl_wavelet.csl" \
   "${WORK}/collectives_2d_subrect/"

cat >"${WORK}/manifest.json" <<EOF
{
  "arch": "wse3",
  "kernel": "spatial_gemm_subrect_add",
  "launch": "main",
  "grid": [${P}, ${P}],
  "tile": { "Mt": ${Mt}, "Kt": ${Kt}, "Nt": ${Nt} },
  "origin": [${Cb}, ${Rb}],
  "consumer": [${CONSUMER_COL}, ${CONSUMER_ROW}],
  "fabric_dims": [${FABRIC_DIMS//,/, }],
  "fabric_offsets": [4, 1],
  "device_dtype": "f32",
  "inputs": [
    { "name": "A", "shape": [$((Mt*P)), $((Kt*P))], "dtype": "f32" },
    { "name": "B", "shape": [$((Kt*P)), $((Nt*P))], "dtype": "f32" },
    { "name": "D", "shape": [$((Mt*P)), $((Nt*P))], "dtype": "f32" }
  ],
  "outputs": [
    { "name": "Y", "shape": [$((Mt*P)), $((Nt*P))], "dtype": "f32" }
  ]
}
EOF

echo "[p3-compose] step 1/2: compile CSL"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${WORK}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FABRIC_DIMS} --fabric-offsets 4,1 \
  --params ${PARAMS} --channels 1"

echo "[p3-compose] step 2/2: run + verify (Y = A@B + D, on-fabric)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p3_gemm_subrect/run_compose.py \
  --artifact '${WORK}/out' --manifest '${WORK}/manifest.json'"

echo "[p3-compose] done."
