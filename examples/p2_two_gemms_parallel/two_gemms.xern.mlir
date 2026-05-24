"xern.kernel"() <{sym_name = "two_gemms"}> ({
^entry(%A1: !xern.tensor<[<"M", 64>, <"K", 64>], f32>,
       %B1: !xern.tensor<[<"K", 64>, <"N", 64>], f32>,
       %D1: !xern.tensor<[<"M", 64>, <"N", 64>], f32>,
       %A2: !xern.tensor<[<"M", 64>, <"K", 64>], f32>,
       %B2: !xern.tensor<[<"K", 64>, <"N", 64>], f32>,
       %D2: !xern.tensor<[<"M", 64>, <"N", 64>], f32>):
  %C1 = "xern.contract"(%A1, %B1) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 64>, <"K", 64>], f32>,
         !xern.tensor<[<"K", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y1 = "xern.add"(%C1, %D1)
      : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>,
         !xern.tensor<[<"M", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %C2 = "xern.contract"(%A2, %B2) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 64>, <"K", 64>], f32>,
         !xern.tensor<[<"K", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y2 = "xern.add"(%C2, %D2)
      : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>,
         !xern.tensor<[<"M", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  "xern.return"(%Y2) : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>) -> ()
}) : () -> ()
