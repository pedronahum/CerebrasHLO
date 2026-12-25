// CerebrasHLO mid-chain unary minimal test (DESIGN.md §17.5 slice 3).
//
// Chain: gemm + add  →  UNARY rmsnorm  →  gemm + add.
//
// The middle xern.rmsnorm operates on the output of the first add
// — i.e. two [1,1] rects in a row in fabric IR. Exercises the
// mid-chain unary stage path in the kernel state machine without
// the pre-norm prefix or softmax.
"xern.kernel"() <{sym_name = "midchain_minimal"}> ({
^entry(%A:  !xern.tensor<[<"M", 64>, <"K", 64>], f32>,
       %B0: !xern.tensor<[<"K", 64>, <"N", 64>], f32>,
       %D0: !xern.tensor<[<"M", 64>, <"N", 64>], f32>,
       %G:  !xern.tensor<[<"N", 64>], f32>,
       %B1: !xern.tensor<[<"N", 64>, <"O", 64>], f32>,
       %D1: !xern.tensor<[<"M", 64>, <"O", 64>], f32>):
  %C0 = "xern.contract"(%A, %B0) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 64>, <"K", 64>], f32>,
         !xern.tensor<[<"K", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y0 = "xern.add"(%C0, %D0)
      : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>,
         !xern.tensor<[<"M", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %N = "xern.rmsnorm"(%Y0, %G)
      : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>,
         !xern.tensor<[<"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %C1 = "xern.contract"(%N, %B1) <{contracted_indices = ["N"]}>
      : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>,
         !xern.tensor<[<"N", 64>, <"O", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"O", 64>], f32>
  %Y1 = "xern.add"(%C1, %D1)
      : (!xern.tensor<[<"M", 64>, <"O", 64>], f32>,
         !xern.tensor<[<"M", 64>, <"O", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"O", 64>], f32>
  "xern.return"(%Y1) : (!xern.tensor<[<"M", 64>, <"O", 64>], f32>) -> ()
}) : () -> ()
