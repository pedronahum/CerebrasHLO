// CerebrasHLO attention fusion (DESIGN.md §17.5 slice 3).
//
// Scaled-dot-product attention as one slice-3 chain (no quantize, no
// causal masking, no per-head broadcast — just the math):
//   S = Q @ K^T
//   P = softmax(S)
//   Y = P @ V
//
// xern-to-fabric (with --gemm-grid=P) lowers this to 4 rects +
// 3 relayouts — the exact shape the slice-3 chained emitter consumes.
// --prefer-distributed routes it to ONE PxP block running two SUMMAs
// with an in-place row-wise softmax (two-phase mpi_x.broadcast for
// max + sum-of-exp) between them. No gather, no scatter, no inter-
// block route — the whole attention scoreboard stays cliff-sharded.
//
// Square shapes (Sq=Sk=N=64) match the slice-3 chain assumption that
// every stage's output cliff matches the next stage's expected A cliff.
//
// The trailing residual-add (`xern.add Y + R`) gives us a [1,1] tail
// op so the front door produces the 2N-rect / 2N-1-relayout shape the
// slice-3 chained emitter consumes. Semantically it's the post-
// attention residual stream — what a real transformer block has next.
"xern.kernel"() <{sym_name = "attention_fused"}> ({
^entry(%Q:  !xern.tensor<[<"T",  64>, <"D",  64>], f32>,
       %XK: !xern.tensor<[<"D",  64>, <"Sk", 64>], f32>,
       %V:  !xern.tensor<[<"Sk", 64>, <"Dv", 64>], f32>,
       %R:  !xern.tensor<[<"T",  64>, <"Dv", 64>], f32>):
  %S = "xern.contract"(%Q, %XK) <{contracted_indices = ["D"]}>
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
