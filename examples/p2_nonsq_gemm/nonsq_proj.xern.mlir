// "Project back" — large K small N (FFN projection / attention output proj).
"xern.kernel"() <{sym_name = "nonsq_gemm_proj"}> ({
^entry(%A: !xern.tensor<[<"M", 64>, <"K", 256>], f32>,
       %B: !xern.tensor<[<"K", 256>, <"N", 64>], f32>,
       %D: !xern.tensor<[<"M", 64>, <"N", 64>], f32>):
  %C = "xern.contract"(%A, %B) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 64>, <"K", 256>], f32>,
         !xern.tensor<[<"K", 256>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y = "xern.add"(%C, %D)
      : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>,
         !xern.tensor<[<"M", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  "xern.return"(%Y) : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>) -> ()
}) : () -> ()
