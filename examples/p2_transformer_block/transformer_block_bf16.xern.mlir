// CerebrasHLO full transformer block in ONE slice-3 dispatch
// (DESIGN.md §17.5 slice 3 + mid-chain unary stages).
//
// Pre-norm attention + pre-norm FFN, including both residual adds,
// fused into a single PxP slice-3 chain. Five stages run in place
// on the same cliff-sharded block:
//
//   stage 0  : xn1 = rmsnorm(X, g1)        ← leading pre-op on A_tile
//   stage 1  : s   = xn1 @ Wk
//              p   = softmax(s)            ← post-op
//   stage 2  : z   = p @ Wv
//              y   = z + r1                ← post-op
//   stage 3* : xn2 = rmsnorm(y, g2)        ← MID-CHAIN unary on C_tile
//   stage 4  : h   = xn2 @ W1
//              a   = gelu(h)               ← post-op
//   stage 5  : o   = a  @ W2
//              res = o + r2                ← post-op (residual)
//
// (* stage_kind_3 = 1 — unary in-place; no SUMMA.)
//
// All shapes square (M=K=N=64) to satisfy the chain assumption that
// each stage's output cliff matches the next stage's expected A cliff.
"xern.kernel"() <{sym_name = "transformer_block"}> ({
^entry(%X:  !xern.tensor<[<"T",  64>, <"D",  64>], bf16>,
       %G1: !xern.tensor<[<"D",  64>], bf16>,
       %Wk: !xern.tensor<[<"D",  64>, <"Sk", 64>], bf16>,
       %Wv: !xern.tensor<[<"Sk", 64>, <"Dv", 64>], bf16>,
       %R1: !xern.tensor<[<"T",  64>, <"Dv", 64>], bf16>,
       %G2: !xern.tensor<[<"Dv", 64>], bf16>,
       %W1: !xern.tensor<[<"Dv", 64>, <"H",  64>], bf16>,
       %W2: !xern.tensor<[<"H",  64>, <"E",  64>], bf16>,
       %R2: !xern.tensor<[<"T",  64>, <"E",  64>], bf16>):
  // ---- Pre-norm attention ----
  %XN1 = "xern.rmsnorm"(%X, %G1)
      : (!xern.tensor<[<"T", 64>, <"D", 64>], bf16>,
         !xern.tensor<[<"D", 64>], bf16>)
      -> !xern.tensor<[<"T", 64>, <"D", 64>], bf16>
  %S = "xern.contract"(%XN1, %Wk) <{contracted_indices = ["D"]}>
      : (!xern.tensor<[<"T",  64>, <"D",  64>], bf16>,
         !xern.tensor<[<"D",  64>, <"Sk", 64>], bf16>)
      -> !xern.tensor<[<"T", 64>, <"Sk", 64>], bf16>
  %P = "xern.reduce"(%S) <{kind = 4 : i32, over_indices = ["Sk"]}>
      : (!xern.tensor<[<"T", 64>, <"Sk", 64>], bf16>)
      -> !xern.tensor<[<"T", 64>, <"Sk", 64>], bf16>
  %Z = "xern.contract"(%P, %Wv) <{contracted_indices = ["Sk"]}>
      : (!xern.tensor<[<"T",  64>, <"Sk", 64>], bf16>,
         !xern.tensor<[<"Sk", 64>, <"Dv", 64>], bf16>)
      -> !xern.tensor<[<"T", 64>, <"Dv", 64>], bf16>
  %Y = "xern.add"(%Z, %R1)
      : (!xern.tensor<[<"T", 64>, <"Dv", 64>], bf16>,
         !xern.tensor<[<"T", 64>, <"Dv", 64>], bf16>)
      -> !xern.tensor<[<"T", 64>, <"Dv", 64>], bf16>
  // ---- Pre-norm FFN ----
  %XN2 = "xern.rmsnorm"(%Y, %G2)
      : (!xern.tensor<[<"T",  64>, <"Dv", 64>], bf16>,
         !xern.tensor<[<"Dv", 64>], bf16>)
      -> !xern.tensor<[<"T", 64>, <"Dv", 64>], bf16>
  %H = "xern.contract"(%XN2, %W1) <{contracted_indices = ["Dv"]}>
      : (!xern.tensor<[<"T",  64>, <"Dv", 64>], bf16>,
         !xern.tensor<[<"Dv", 64>, <"H",  64>], bf16>)
      -> !xern.tensor<[<"T", 64>, <"H", 64>], bf16>
  %A = "xern.gelu"(%H)
      : (!xern.tensor<[<"T", 64>, <"H", 64>], bf16>)
      -> !xern.tensor<[<"T", 64>, <"H", 64>], bf16>
  %O = "xern.contract"(%A, %W2) <{contracted_indices = ["H"]}>
      : (!xern.tensor<[<"T", 64>, <"H", 64>], bf16>,
         !xern.tensor<[<"H", 64>, <"E", 64>], bf16>)
      -> !xern.tensor<[<"T", 64>, <"E", 64>], bf16>
  %Out = "xern.add"(%O, %R2)
      : (!xern.tensor<[<"T", 64>, <"E", 64>], bf16>,
         !xern.tensor<[<"T", 64>, <"E", 64>], bf16>)
      -> !xern.tensor<[<"T", 64>, <"E", 64>], bf16>
  "xern.return"(%Out) : (!xern.tensor<[<"T", 64>, <"E", 64>], bf16>) -> ()
}) : () -> ()
