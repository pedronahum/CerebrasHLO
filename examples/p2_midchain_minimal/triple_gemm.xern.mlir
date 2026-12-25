// 3-stage gemm-only chain to test if the refactor handles 3 stages.
"xern.kernel"() <{sym_name = "triple_gemm"}> ({
^entry(%A:  !xern.tensor<[<"M", 64>, <"K", 64>], f32>,
       %B0: !xern.tensor<[<"K", 64>, <"N", 64>], f32>,
       %D0: !xern.tensor<[<"M", 64>, <"N", 64>], f32>,
       %B1: !xern.tensor<[<"N", 64>, <"P", 64>], f32>,
       %D1: !xern.tensor<[<"M", 64>, <"P", 64>], f32>,
       %B2: !xern.tensor<[<"P", 64>, <"Q", 64>], f32>,
       %D2: !xern.tensor<[<"M", 64>, <"Q", 64>], f32>):
  %C0 = "xern.contract"(%A, %B0) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 64>, <"K", 64>], f32>,
         !xern.tensor<[<"K", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y0 = "xern.add"(%C0, %D0)
      : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>,
         !xern.tensor<[<"M", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %C1 = "xern.contract"(%Y0, %B1) <{contracted_indices = ["N"]}>
      : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>,
         !xern.tensor<[<"N", 64>, <"P", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"P", 64>], f32>
  %Y1 = "xern.add"(%C1, %D1)
      : (!xern.tensor<[<"M", 64>, <"P", 64>], f32>,
         !xern.tensor<[<"M", 64>, <"P", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"P", 64>], f32>
  %C2 = "xern.contract"(%Y1, %B2) <{contracted_indices = ["P"]}>
      : (!xern.tensor<[<"M", 64>, <"P", 64>], f32>,
         !xern.tensor<[<"P", 64>, <"Q", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"Q", 64>], f32>
  %Y2 = "xern.add"(%C2, %D2)
      : (!xern.tensor<[<"M", 64>, <"Q", 64>], f32>,
         !xern.tensor<[<"M", 64>, <"Q", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"Q", 64>], f32>
  "xern.return"(%Y2) : (!xern.tensor<[<"M", 64>, <"Q", 64>], f32>) -> ()
}) : () -> ()
