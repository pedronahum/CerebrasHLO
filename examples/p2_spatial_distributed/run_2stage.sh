#!/usr/bin/env bash
# Slice 3 multi-stage: 2 SUMMA + add stages staying cliff-distributed (no
# gather/scatter between stages).
set -euo pipefail

VM=${CEREBRAS_VM:-cs_sdk}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SRC="${REPO}/kernels/spatial_gemm_subrect"
WORK="${REPO}/examples/p2_spatial_distributed/csl_2stage"

P=4; Mt=16; Kt=16; Nt=16; Cb=1; Rb=0
W=$((Cb + P + 1))
H=$((Rb + P))
N_STAGES=2

PARAMS="W:${W},H:${H},Cb:${Cb},Rb:${Rb},P:${P},Mt:${Mt},Kt:${Kt},Nt:${Nt},post_op:1,num_stages:${N_STAGES}"
FABRIC_DIMS="$((W + 7)),$((H + 2))"
FABRIC_OFFSETS="4,1"

echo "[dist-2stage] (W,H)=(${W},${H}) origin=(${Cb},${Rb})  P=${P}  M=K=N=$((Mt*P))  N_STAGES=${N_STAGES}"
echo "[dist-2stage] cslc params=${PARAMS}"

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
  "kernel": "spatial_distributed_2stage",
  "launch": "main",
  "P": ${P},
  "Mt": ${Mt}, "Kt": ${Kt}, "Nt": ${Nt},
  "origin": [${Cb}, ${Rb}],
  "num_stages": ${N_STAGES},
  "fabric_dims": [${FABRIC_DIMS//,/, }],
  "fabric_offsets": [${FABRIC_OFFSETS//,/, }]
}
EOF

echo "[dist-2stage] step 1/2: compile CSL"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
  --source-dir '${WORK}' --top layout.csl --out out \
  --arch wse3 --fabric-dims ${FABRIC_DIMS} --fabric-offsets ${FABRIC_OFFSETS} \
  --params ${PARAMS} --channels 1"

echo "[dist-2stage] step 2/2: run + verify  Y = (A@B0 + D0)@B1 + D1  (no gather between)"
limactl shell "${VM}" -- bash -lc "cd '${REPO}' && cs_python examples/p2_spatial_distributed/run_distributed_2stage.py \
  --artifact '${WORK}/out' --manifest '${WORK}/manifest.json'"

echo "[dist-2stage] done."
