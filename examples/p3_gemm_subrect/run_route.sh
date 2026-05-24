#!/usr/bin/env bash
# CerebrasHLO P3 sub-rect SUMMA: gather + on-fabric route (slice 2c.2).
#
# Same SUMMA + post-gather chain as run_gather.sh, plus a final hop where
# PE(Cb, Rb) pushes the gathered M*N tensor on a route to a downstream
# [1,1] consumer cell at PE(Cb-1, Rb). The consumer (pe_consumer.csl) is
# a passthrough — it copies the received tensor into a host-visible export
# `D_full`. Proves the on-fabric inter-rect data motion end to end before
# slice 2c.3 swaps in a real compute kernel on the consumer.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SRC="${REPO}/kernels/spatial_gemm_subrect"
WORK="${REPO}/examples/p3_gemm_subrect/csl_route"

P=4
Mt=4
Kt=4
Nt=4
# Consumer at (0, 0), sub-block at (1, 0): one-hop WEST route from
# PE(Cb, Rb) = PE(1, 0) to consumer PE(0, 0).
Cb=1
Rb=0
W=$((Cb + P + 3))     # = 8
H=$((Rb + P + 1))     # = 5
CONSUMER_COL=0
CONSUMER_ROW=0
ROUTE_COLOR_ID=2      # c2d uses 0/1/4/5, gather uses 6..20, memcpy reserves 21-23 — 2/3 are free

PARAMS="W:${W},H:${H},Cb:${Cb},Rb:${Rb},P:${P},Mt:${Mt},Kt:${Kt},Nt:${Nt},gather:1,route_out:1,route_color_id:${ROUTE_COLOR_ID},consumer_col:${CONSUMER_COL},consumer_row:${CONSUMER_ROW}"
FABRIC_DIMS="$((W + 7)),$((H + 2))"

echo "[p3-subrect-route] (W,H)=(${W},${H})  origin=(${Cb},${Rb})  P=${P}  consumer=(${CONSUMER_COL},${CONSUMER_ROW})"
echo "[p3-subrect-route] cslc params=${PARAMS}"

rm -rf "${WORK}"
mkdir -p "${WORK}/collectives_2d_subrect"
cp "${SRC}/layout.csl" "${SRC}/pe.csl" "${SRC}/filler.csl" \
   "${SRC}/pe_consumer.csl" "${SRC}/my_broadcast.csl" "${WORK}/"
cp "${SRC}/collectives_2d_subrect/params.csl" \
   "${SRC}/collectives_2d_subrect/pe.csl" \
   "${SRC}/collectives_2d_subrect/ctrl_wavelet.csl" \
   "${WORK}/collectives_2d_subrect/"

cat >"${WORK}/manifest.json" <<EOF
{
  "arch": "wse3",
  "kernel": "spatial_gemm_subrect_route",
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
    { "name": "B", "shape": [$((Kt*P)), $((Nt*P))], "dtype": "f32" }
  ],
  "outputs": [
    { "name": "D_full", "shape": [$((Mt*P)), $((Nt*P))], "dtype": "f32" }
  ]
}
EOF

echo "[p3-subrect-route] step 1/2: compile CSL"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${WORK}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FABRIC_DIMS} --fabric-offsets 4,1 \
  --params ${PARAMS} --channels 1"

echo "[p3-subrect-route] step 2/2: run + verify (read D_full from consumer)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p3_gemm_subrect/run_route.py \
  --artifact '${WORK}/out' --manifest '${WORK}/manifest.json'"

echo "[p3-subrect-route] done."
