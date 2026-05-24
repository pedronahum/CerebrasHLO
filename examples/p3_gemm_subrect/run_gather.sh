#!/usr/bin/env bash
# CerebrasHLO P3 sub-rect SUMMA with post-SUMMA gather (DESIGN.md §17.5 slice 2c.1).
#
# Same SUMMA + sub-rect setup as run.sh, but cslc gets `gather:1` so the
# extended pe.csl chains each PE's C_tile along a P*P-1 snake of hop colours
# onto PE(Cb, Rb). The host pulls the gathered M*N result from a single PE
# via the new `C_full` export — proving the on-fabric gather works end to
# end before slice 2c.2 wires the route to a downstream [1,1] cell.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SRC="${REPO}/kernels/spatial_gemm_subrect"
WORK="${REPO}/examples/p3_gemm_subrect/csl_gather"

# Smaller P than run.sh — keeps the per-PE gather_buf (P*P*Mt*Nt*4 bytes)
# well under the WSE PE memory budget while still exercising the snake.
P=4
Mt=4
Kt=4
Nt=4
Cb=2
Rb=1
W=$((Cb + P + 3))
H=$((Rb + P + 1))

PARAMS="W:${W},H:${H},Cb:${Cb},Rb:${Rb},P:${P},Mt:${Mt},Kt:${Kt},Nt:${Nt},gather:1"
FABRIC_DIMS="$((W + 7)),$((H + 2))"
FABRIC_OFFSETS="4,1"

echo "[p3-subrect-gather] (W,H)=(${W},${H})  origin=(${Cb},${Rb})  P=${P}  tile=(${Mt},${Kt},${Nt})  gather=1"
echo "[p3-subrect-gather] cslc params=${PARAMS}"

rm -rf "${WORK}"
mkdir -p "${WORK}/collectives_2d_subrect"
cp "${SRC}/layout.csl" "${SRC}/pe.csl" "${SRC}/filler.csl" \
   "${SRC}/my_broadcast.csl" "${WORK}/"
cp "${SRC}/collectives_2d_subrect/params.csl" \
   "${SRC}/collectives_2d_subrect/pe.csl" \
   "${SRC}/collectives_2d_subrect/ctrl_wavelet.csl" \
   "${WORK}/collectives_2d_subrect/"

cat >"${WORK}/manifest.json" <<EOF
{
  "arch": "wse3",
  "kernel": "spatial_gemm_subrect_gather",
  "launch": "main",
  "grid": [${P}, ${P}],
  "tile": { "Mt": ${Mt}, "Kt": ${Kt}, "Nt": ${Nt} },
  "origin": [${Cb}, ${Rb}],
  "fabric_dims": [${FABRIC_DIMS//,/, }],
  "fabric_offsets": [4, 1],
  "device_dtype": "f32",
  "inputs": [
    { "name": "A", "shape": [$((Mt*P)), $((Kt*P))], "dtype": "f32" },
    { "name": "B", "shape": [$((Kt*P)), $((Nt*P))], "dtype": "f32" }
  ],
  "outputs": [
    { "name": "C_full", "shape": [$((Mt*P)), $((Nt*P))], "dtype": "f32" }
  ]
}
EOF

echo "[p3-subrect-gather] step 1/2: compile CSL"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${WORK}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FABRIC_DIMS} --fabric-offsets ${FABRIC_OFFSETS} \
  --params ${PARAMS} --channels 1"

echo "[p3-subrect-gather] step 2/2: run + verify (read C_full from PE(${Cb},${Rb}))"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p3_gemm_subrect/run_gather.py \
  --artifact '${WORK}/out' --manifest '${WORK}/manifest.json'"

echo "[p3-subrect-gather] done."
