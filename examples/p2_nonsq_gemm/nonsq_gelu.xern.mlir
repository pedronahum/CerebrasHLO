"xern.kernel"() <{sym_name = "nonsq_gemm_gelu"}> ({
^entry(%A: !xern.tensor<[<"M", 64>, <"K", 64>], f32>,
       %B: !xern.tensor<[<"K", 64>, <"N", 256>], f32>):
  %C = "xern.contract"(%A, %B) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 64>, <"K", 64>], f32>,
         !xern.tensor<[<"K", 64>, <"N", 256>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 256>], f32>
  %Y = "xern.gelu"(%C)
      : (!xern.tensor<[<"M", 64>, <"N", 256>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 256>], f32>
  "xern.return"(%Y) : (!xern.tensor<[<"M", 64>, <"N", 256>], f32>) -> ()
}) : () -> ()
