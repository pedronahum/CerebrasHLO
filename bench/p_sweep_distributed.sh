#!/usr/bin/env bash
# Slice-3 distributed P-sweep: validates the substrate at P > 4.
# Single-stage (post_op=add). Captures cycle count.
#
#   P=8 Mt=4 bench/p_sweep_distributed.sh
#   P=16 Mt=2 bench/p_sweep_distributed.sh
set -euo pipefail

P=${P:-8}
Mt=${Mt:-4}
Kt=${Kt:-${Mt}}
Nt=${Nt:-${Mt}}
Cb=${Cb:-1}
Rb=${Rb:-0}

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SRC="${REPO}/kernels/spatial_gemm_subrect"
WORK="${REPO}/bench/results/p_sweep_dist_P${P}_Mt${Mt}"

W=$((Cb + P + 1))
H=$((Rb + P))
PARAMS="W:${W},H:${H},Cb:${Cb},Rb:${Rb},P:${P},Mt:${Mt},Kt:${Kt},Nt:${Nt},post_op:1"
FABRIC_DIMS="$((W + 7)),$((H + 2))"
FABRIC_OFFSETS="4,1"

echo "[dist-sweep] P=${P} Mt=${Mt}  M=K=N=$((Mt*P))  fabric=${FABRIC_DIMS}"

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
  "kernel": "spatial_distributed",
  "launch": "main",
  "P": ${P},
  "Mt": ${Mt}, "Kt": ${Kt}, "Nt": ${Nt},
  "origin": [${Cb}, ${Rb}],
  "fabric_dims": [${FABRIC_DIMS//,/, }],
  "fabric_offsets": [${FABRIC_OFFSETS//,/, }]
}
EOF

echo "[dist-sweep] compile"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${WORK}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FABRIC_DIMS} --fabric-offsets ${FABRIC_OFFSETS} \
  --params ${PARAMS} --channels 1"

echo "[dist-sweep] simulate + parity"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_spatial_distributed/run_distributed.py \
  --artifact '${WORK}/out' --manifest '${WORK}/manifest.json'"
