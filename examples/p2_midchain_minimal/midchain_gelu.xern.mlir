// Mid-chain unary with a SYNC op (gelu, no mpi_x reduce).
// Chain: gemm+add -> UGELU -> gemm+add.
"xern.kernel"() <{sym_name = "midchain_gelu"}> ({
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
  %G = "xern.gelu"(%Y0)
      : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %C1 = "xern.contract"(%G, %B1) <{contracted_indices = ["N"]}>
      : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>,
         !xern.tensor<[<"N", 64>, <"O", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"O", 64>], f32>
  %Y1 = "xern.add"(%C1, %D1)
      : (!xern.tensor<[<"M", 64>, <"O", 64>], f32>,
         !xern.tensor<[<"M", 64>, <"O", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"O", 64>], f32>
  "xern.return"(%Y1) : (!xern.tensor<[<"M", 64>, <"O", 64>], f32>) -> ()
}) : () -> ()
