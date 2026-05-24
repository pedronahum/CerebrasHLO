#!/usr/bin/env bash
# CerebrasHLO P3 sub-rect SUMMA orchestrator (DESIGN.md §17.5 slice 2b.1).
#
# Compiles kernels/spatial_gemm_subrect/ with a non-zero (Cb, Rb) origin
# inside a wider (W, H) grid, runs SUMMA on the [Cb..Cb+P) x [Rb..Rb+P)
# sub-block, and verifies parity. Same SUMMA algorithm as p3_gemm but with
# the vendor-forked <collectives_2d_subrect> module so the broadcasts stay
# confined to the sub-block rather than spanning the global rectangle.
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SRC="${REPO}/kernels/spatial_gemm_subrect"
WORK="${REPO}/examples/p3_gemm_subrect/csl"

# SUMMA parameters — Cb/Rb chosen so the sub-block does NOT sit at (0,0).
# This is what makes the test meaningful: if c2d's NUM_PES or pe_id were
# still bound to the wafer coordinate, broadcasts would mis-route.
P=4
Mt=14
Kt=14
Nt=14
Cb=2  # sub-block first column inside the wider grid
Rb=1  # sub-block first row    inside the wider grid
W=$((Cb + P + 3))  # = 9: SUMMA tile + 3-column right margin
H=$((Rb + P + 1))  # = 6: SUMMA tile + 1-row    bottom margin

PARAMS="W:${W},H:${H},Cb:${Cb},Rb:${Rb},P:${P},Mt:${Mt},Kt:${Kt},Nt:${Nt}"
FABRIC_DIMS="$((W + 7)),$((H + 2))"
FABRIC_OFFSETS="4,1"

echo "[p3-subrect] (W,H)=(${W},${H})  origin=(${Cb},${Rb})  P=${P}  tile=(${Mt},${Kt},${Nt})"
echo "[p3-subrect] cslc params=${PARAMS}  fabric-dims=${FABRIC_DIMS}"

# Stage the source files in a fresh working directory (cslc writes its
# artifact dir under --source-dir; we don't want that inside the vendored
# kernel tree).
rm -rf "${WORK}"
mkdir -p "${WORK}/collectives_2d_subrect"
cp "${SRC}/layout.csl" "${SRC}/pe.csl" "${SRC}/filler.csl" \
   "${SRC}/my_broadcast.csl" "${WORK}/"
cp "${SRC}/collectives_2d_subrect/params.csl" \
   "${SRC}/collectives_2d_subrect/pe.csl" \
   "${SRC}/collectives_2d_subrect/ctrl_wavelet.csl" \
   "${WORK}/collectives_2d_subrect/"

# Hand-written manifest for the host runner: the data layout matches the
# standalone p3_gemm SUMMA (block-distributed across the PxP tile), only
# the per-PE x,y origin shifts by (Cb, Rb).
cat >"${WORK}/manifest.json" <<EOF
{
  "arch": "wse3",
  "kernel": "spatial_gemm_subrect",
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
    { "name": "C", "shape": [$((Mt*P)), $((Nt*P))], "dtype": "f32" }
  ]
}
EOF

echo "[p3-subrect] step 1/2: compile CSL (cslc driver)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${WORK}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FABRIC_DIMS} --fabric-offsets ${FABRIC_OFFSETS} \
  --params ${PARAMS} --channels 1"

echo "[p3-subrect] step 2/2: run + verify (origin shift exercised)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p3_gemm_subrect/run_subrect.py \
  --artifact '${WORK}/out' --manifest '${WORK}/manifest.json'"

echo "[p3-subrect] done."
