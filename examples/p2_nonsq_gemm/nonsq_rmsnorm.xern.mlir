"xern.kernel"() <{sym_name = "nonsq_gemm_rmsnorm"}> ({
^entry(%A: !xern.tensor<[<"M", 64>, <"K", 64>], f32>,
       %B: !xern.tensor<[<"K", 64>, <"N", 128>], f32>,
       %gamma: !xern.tensor<[<"N", 128>], f32>):
  %C = "xern.contract"(%A, %B) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 64>, <"K", 64>], f32>,
         !xern.tensor<[<"K", 64>, <"N", 128>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 128>], f32>
  %Y = "xern.rmsnorm"(%C, %gamma)
      : (!xern.tensor<[<"M", 64>, <"N", 128>], f32>,
         !xern.tensor<[<"N", 128>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 128>], f32>
  "xern.return"(%Y) : (!xern.tensor<[<"M", 64>, <"N", 128>], f32>) -> ()
}) : () -> ()
