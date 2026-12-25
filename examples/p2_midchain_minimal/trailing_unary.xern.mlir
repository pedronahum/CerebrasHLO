// 2-stage chain ending in a trailing unary (no gemm after the unary).
"xern.kernel"() <{sym_name = "trailing_unary"}> ({
^entry(%A:  !xern.tensor<[<"M", 64>, <"K", 64>], f32>,
       %B0: !xern.tensor<[<"K", 64>, <"N", 64>], f32>,
       %D0: !xern.tensor<[<"M", 64>, <"N", 64>], f32>):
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
  "xern.return"(%G) : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>) -> ()
}) : () -> ()
