// CerebrasHLO P2 spatial-then-softmax (DESIGN.md §17.5 slice 3).
//
// Gemm + row-wise softmax composed program — the attention-score
// nonlinearity. With --prefer-distributed the front-door IR (shard[P,P]
// gemm + program-level relayout + [1,1] @softmax) auto-lowers to one
// slice-3 PxP block that runs SUMMA + the two-phase per-row softmax
// reduction (max + sum-of-exp) in place across the cliff shards. Plain
// softmax (scale=1.0); attention pre-scale (1/sqrt(d)) plumbs through
// the future xern op attribute.
"xern.kernel"() <{sym_name = "spatial_then_softmax"}> ({
^entry(%A: !xern.tensor<[<"M", 64>, <"K", 64>], f32>,
       %B: !xern.tensor<[<"K", 64>, <"N", 64>], f32>):
  %S = "xern.contract"(%A, %B) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 64>, <"K", 64>], f32>,
         !xern.tensor<[<"K", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y = "xern.reduce"(%S) <{kind = 4 : i32, over_indices = ["N"]}>
      : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  "xern.return"(%Y) : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>) -> ()
}) : () -> ()
