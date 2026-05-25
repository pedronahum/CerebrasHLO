"xern.kernel"() <{sym_name = "nonsq_gemm_add_bf16"}> ({
^entry(%A: !xern.tensor<[<"M", 64>, <"K", 64>], bf16>,
       %B: !xern.tensor<[<"K", 64>, <"N", 256>], bf16>,
       %D: !xern.tensor<[<"M", 64>, <"N", 256>], bf16>):
  %C = "xern.contract"(%A, %B) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 64>, <"K", 64>], bf16>,
         !xern.tensor<[<"K", 64>, <"N", 256>], bf16>)
      -> !xern.tensor<[<"M", 64>, <"N", 256>], bf16>
  %Y = "xern.add"(%C, %D)
      : (!xern.tensor<[<"M", 64>, <"N", 256>], bf16>,
         !xern.tensor<[<"M", 64>, <"N", 256>], bf16>)
      -> !xern.tensor<[<"M", 64>, <"N", 256>], bf16>
  "xern.return"(%Y) : (!xern.tensor<[<"M", 64>, <"N", 256>], bf16>) -> ()
}) : () -> ()
