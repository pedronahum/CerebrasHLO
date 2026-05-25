// CerebrasHLO pre-norm attention block (DESIGN.md §17.5 slice 3).
//
// Combines pre-norm rmsnorm + attention fusion into ONE slice-3
// dispatch — the transformer attention block:
//
//   xn = rmsnorm(x, g)           ← runs on A_tile before the chain
//   s  = xn @ Kᵀ                  ← stage 0 gemm
//   p  = softmax(s)               ← stage 0 softmax post-op
//   z  = p  @ V                   ← stage 1 gemm
//   y  = z + r                    ← stage 1 residual add
//
// All five ops run on ONE PxP block, stays-distributed cliff-sharded.
// The IR shape is 5 rects + 4 relayouts with a leading [1,1] @rmsnorm
// (stripped by the emitter into pre_op_kind=6) and a 2-stage chain
// behind it (softmax post-op stage 0 + add post-op stage 1).
"xern.kernel"() <{sym_name = "prenorm_attention"}> ({
^entry(%X:  !xern.tensor<[<"T",  64>, <"D",  64>], f32>,
       %G:  !xern.tensor<[<"D",  64>], f32>,
       %XK: !xern.tensor<[<"D",  64>, <"Sk", 64>], f32>,
       %V:  !xern.tensor<[<"Sk", 64>, <"Dv", 64>], f32>,
       %R:  !xern.tensor<[<"T",  64>, <"Dv", 64>], f32>):
  %XN = "xern.rmsnorm"(%X, %G)
      : (!xern.tensor<[<"T", 64>, <"D", 64>], f32>,
         !xern.tensor<[<"D", 64>], f32>)
      -> !xern.tensor<[<"T", 64>, <"D", 64>], f32>
  %S = "xern.contract"(%XN, %XK) <{contracted_indices = ["D"]}>
      : (!xern.tensor<[<"T",  64>, <"D",  64>], f32>,
         !xern.tensor<[<"D",  64>, <"Sk", 64>], f32>)
      -> !xern.tensor<[<"T", 64>, <"Sk", 64>], f32>
  %P = "xern.reduce"(%S) <{kind = 4 : i32, over_indices = ["Sk"]}>
      : (!xern.tensor<[<"T", 64>, <"Sk", 64>], f32>)
      -> !xern.tensor<[<"T", 64>, <"Sk", 64>], f32>
  %Z = "xern.contract"(%P, %V) <{contracted_indices = ["Sk"]}>
      : (!xern.tensor<[<"T",  64>, <"Sk", 64>], f32>,
         !xern.tensor<[<"Sk", 64>, <"Dv", 64>], f32>)
      -> !xern.tensor<[<"T", 64>, <"Dv", 64>], f32>
  %Y = "xern.add"(%Z, %R)
      : (!xern.tensor<[<"T", 64>, <"Dv", 64>], f32>,
         !xern.tensor<[<"T", 64>, <"Dv", 64>], f32>)
      -> !xern.tensor<[<"T", 64>, <"Dv", 64>], f32>
  "xern.return"(%Y) : (!xern.tensor<[<"T", 64>, <"Dv", 64>], f32>) -> ()
}) : () -> ()
