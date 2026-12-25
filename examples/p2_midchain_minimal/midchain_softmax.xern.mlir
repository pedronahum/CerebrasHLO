// Mid-chain unary with the ASYNC softmax post-op.
// Chain: gemm+add -> USOFTMAX -> gemm+add.
//
// Exercises the unary path through softmax_start's two-phase mpi_x
// reduction (max + sum-of-exp) followed by a downstream gemm — which
// re-uses the same mpi_x machinery for SUMMA's row broadcasts.
"xern.kernel"() <{sym_name = "midchain_softmax"}> ({
^entry(%A:  !xern.tensor<[<"M", 64>, <"K", 64>], f32>,
       %B0: !xern.tensor<[<"K", 64>, <"N", 64>], f32>,
       %D0: !xern.tensor<[<"M", 64>, <"N", 64>], f32>,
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
  %S = "xern.reduce"(%Y0) <{kind = 4 : i32, over_indices = ["N"]}>
      : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %C1 = "xern.contract"(%S, %B1) <{contracted_indices = ["N"]}>
      : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>,
         !xern.tensor<[<"N", 64>, <"O", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"O", 64>], f32>
  %Y1 = "xern.add"(%C1, %D1)
      : (!xern.tensor<[<"M", 64>, <"O", 64>], f32>,
         !xern.tensor<[<"M", 64>, <"O", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"O", 64>], f32>
  "xern.return"(%Y1) : (!xern.tensor<[<"M", 64>, <"O", 64>], f32>) -> ()
}) : () -> ()
