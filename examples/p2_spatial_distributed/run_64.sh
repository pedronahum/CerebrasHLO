#!/usr/bin/env bash
# Slice 3 stays-distributed @ M=K=N=64 (same Mt=Kt=Nt=16 as the slice-2d
# M=64 path, but no gather/scatter — output stays cliff-sharded).
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SRC="${REPO}/kernels/spatial_gemm_subrect"
WORK="${REPO}/examples/p2_spatial_distributed/csl_64"

P=4; Mt=16; Kt=16; Nt=16; Cb=1; Rb=0
W=$((Cb + P + 1))
H=$((Rb + P))
PARAMS="W:${W},H:${H},Cb:${Cb},Rb:${Rb},P:${P},Mt:${Mt},Kt:${Kt},Nt:${Nt},post_op:1"
FABRIC_DIMS="$((W + 7)),$((H + 2))"
FABRIC_OFFSETS="4,1"

echo "[distributed-64] (W,H)=(${W},${H}) origin=(${Cb},${Rb})  P=${P}  M=K=N=$((Mt*P))"
echo "[distributed-64] cslc params=${PARAMS}"

rm -rf "${WORK}"
mkdir -p "${WORK}/collectives_2d_subrect"
cp "${SRC}/layout_distributed.csl" "${WORK}/layout.csl"
cp "${SRC}/pe_distributed.csl" "${WORK}/pe.csl"
cp "${SRC}/filler.csl" "${SRC}/my_broadcast.csl" "${WORK}/"
cp "${SRC}/collectives_2d_subrect/params.csl" \
   "${SRC}/collectives_2d_subrect/pe.csl" \
   "${SRC}/collectives_2d_subrect/ctrl_wavelet.csl" \
   "${WORK}/collectives_2d_subrect/"
cat >"${WORK}/manifest.json" <<EOF
{
  "kernel": "spatial_distributed_64",
  "launch": "main",
  "P": ${P},
  "Mt": ${Mt}, "Kt": ${Kt}, "Nt": ${Nt},
  "origin": [${Cb}, ${Rb}],
  "fabric_dims": [${FABRIC_DIMS//,/, }],
  "fabric_offsets": [${FABRIC_OFFSETS//,/, }]
}
EOF

echo "[distributed-64] step 1/2: compile CSL"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${WORK}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FABRIC_DIMS} --fabric-offsets ${FABRIC_OFFSETS} \
  --params ${PARAMS} --channels 1"

echo "[distributed-64] step 2/2: run + verify"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_spatial_distributed/run_distributed.py \
  --artifact '${WORK}/out' --manifest '${WORK}/manifest.json'"
echo "[distributed-64] done."
