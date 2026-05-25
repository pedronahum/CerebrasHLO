#!/usr/bin/env python3
"""Generate transformer_block.xern.mlir at a parameterized M (= K = N).

Same five-stage chain (with leading pre-norm and mid-chain rmsnorm)
as the hand-written transformer_block.xern.mlir; the only difference
is M, so we can sweep memory/cycle scaling without re-hand-writing
the IR. Usage:
    python3 gen_xern.py --M 128 --out transformer_block_M128.xern.mlir
"""
import argparse
import sys
from pathlib import Path


TEMPLATE = """\
// CerebrasHLO full transformer block at M=K=N={M} (generated).
//
// Same shape as transformer_block.xern.mlir but parameterised on M so
// the perf sweep can re-emit at M=16/32/64/128/... Square dims keep
// the slice-3 chain assumption (each stage's output cliff matches the
// next stage's expected A cliff) intact.
"xern.kernel"() <{{sym_name = "transformer_block_M{M}"}}> ({{
^entry(%X:  !xern.tensor<[<"T",  {M}>, <"D",  {M}>], f32>,
       %G1: !xern.tensor<[<"D",  {M}>], f32>,
       %Wk: !xern.tensor<[<"D",  {M}>, <"Sk", {M}>], f32>,
       %Wv: !xern.tensor<[<"Sk", {M}>, <"Dv", {M}>], f32>,
       %R1: !xern.tensor<[<"T",  {M}>, <"Dv", {M}>], f32>,
       %G2: !xern.tensor<[<"Dv", {M}>], f32>,
       %W1: !xern.tensor<[<"Dv", {M}>, <"H",  {M}>], f32>,
       %W2: !xern.tensor<[<"H",  {M}>, <"E",  {M}>], f32>,
       %R2: !xern.tensor<[<"T",  {M}>, <"E",  {M}>], f32>):
  %XN1 = "xern.rmsnorm"(%X, %G1) : (!xern.tensor<[<"T", {M}>, <"D", {M}>], f32>, !xern.tensor<[<"D", {M}>], f32>) -> !xern.tensor<[<"T", {M}>, <"D", {M}>], f32>
  %S = "xern.contract"(%XN1, %Wk) <{{contracted_indices = ["D"]}}> : (!xern.tensor<[<"T",  {M}>, <"D",  {M}>], f32>, !xern.tensor<[<"D",  {M}>, <"Sk", {M}>], f32>) -> !xern.tensor<[<"T", {M}>, <"Sk", {M}>], f32>
  %P = "xern.reduce"(%S) <{{kind = 4 : i32, over_indices = ["Sk"], scale = {scale} : f32}}> : (!xern.tensor<[<"T", {M}>, <"Sk", {M}>], f32>) -> !xern.tensor<[<"T", {M}>, <"Sk", {M}>], f32>
  %Z = "xern.contract"(%P, %Wv) <{{contracted_indices = ["Sk"]}}> : (!xern.tensor<[<"T",  {M}>, <"Sk", {M}>], f32>, !xern.tensor<[<"Sk", {M}>, <"Dv", {M}>], f32>) -> !xern.tensor<[<"T", {M}>, <"Dv", {M}>], f32>
  %Y = "xern.add"(%Z, %R1) : (!xern.tensor<[<"T", {M}>, <"Dv", {M}>], f32>, !xern.tensor<[<"T", {M}>, <"Dv", {M}>], f32>) -> !xern.tensor<[<"T", {M}>, <"Dv", {M}>], f32>
  %XN2 = "xern.rmsnorm"(%Y, %G2) : (!xern.tensor<[<"T", {M}>, <"Dv", {M}>], f32>, !xern.tensor<[<"Dv", {M}>], f32>) -> !xern.tensor<[<"T", {M}>, <"Dv", {M}>], f32>
  %H = "xern.contract"(%XN2, %W1) <{{contracted_indices = ["Dv"]}}> : (!xern.tensor<[<"T", {M}>, <"Dv", {M}>], f32>, !xern.tensor<[<"Dv", {M}>, <"H", {M}>], f32>) -> !xern.tensor<[<"T", {M}>, <"H", {M}>], f32>
  %A = "xern.gelu"(%H) : (!xern.tensor<[<"T", {M}>, <"H", {M}>], f32>) -> !xern.tensor<[<"T", {M}>, <"H", {M}>], f32>
  %O = "xern.contract"(%A, %W2) <{{contracted_indices = ["H"]}}> : (!xern.tensor<[<"T", {M}>, <"H", {M}>], f32>, !xern.tensor<[<"H", {M}>, <"E", {M}>], f32>) -> !xern.tensor<[<"T", {M}>, <"E", {M}>], f32>
  %Out = "xern.add"(%O, %R2) : (!xern.tensor<[<"T", {M}>, <"E", {M}>], f32>, !xern.tensor<[<"T", {M}>, <"E", {M}>], f32>) -> !xern.tensor<[<"T", {M}>, <"E", {M}>], f32>
  "xern.return"(%Out) : (!xern.tensor<[<"T", {M}>, <"E", {M}>], f32>) -> ()
}}) : () -> ()
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, required=True,
                    help="Square problem size (M = K = N).")
    ap.add_argument("--scale", type=float, default=None,
                    help="Softmax pre-scale; default 1/sqrt(M).")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    scale = args.scale if args.scale is not None else (1.0 / (args.M ** 0.5))
    Path(args.out).write_text(
        TEMPLATE.format(M=args.M, scale=f"{scale}"))
    print(f"wrote {args.out}  (M={args.M}, softmax scale={scale})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
