"xern.kernel"() <{sym_name = "chained_3"}> ({
^entry(%A1: !xern.tensor<[<"M", 16>, <"K", 16>], f32>,
       %B1: !xern.tensor<[<"K", 16>, <"N", 16>], f32>,
       %D1: !xern.tensor<[<"M", 16>, <"N", 16>], f32>,
       %B2: !xern.tensor<[<"N", 16>, <"P", 16>], f32>,
       %D2: !xern.tensor<[<"M", 16>, <"P", 16>], f32>,
       %B3: !xern.tensor<[<"P", 16>, <"Q", 16>], f32>,
       %D3: !xern.tensor<[<"M", 16>, <"Q", 16>], f32>):
  %C1 = "xern.contract"(%A1, %B1) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 16>, <"K", 16>], f32>, !xern.tensor<[<"K", 16>, <"N", 16>], f32>)
      -> !xern.tensor<[<"M", 16>, <"N", 16>], f32>
  %Y1 = "xern.add"(%C1, %D1)
      : (!xern.tensor<[<"M", 16>, <"N", 16>], f32>, !xern.tensor<[<"M", 16>, <"N", 16>], f32>)
      -> !xern.tensor<[<"M", 16>, <"N", 16>], f32>
  %C2 = "xern.contract"(%Y1, %B2) <{contracted_indices = ["N"]}>
      : (!xern.tensor<[<"M", 16>, <"N", 16>], f32>, !xern.tensor<[<"N", 16>, <"P", 16>], f32>)
      -> !xern.tensor<[<"M", 16>, <"P", 16>], f32>
  %Y2 = "xern.add"(%C2, %D2)
      : (!xern.tensor<[<"M", 16>, <"P", 16>], f32>, !xern.tensor<[<"M", 16>, <"P", 16>], f32>)
      -> !xern.tensor<[<"M", 16>, <"P", 16>], f32>
  %C3 = "xern.contract"(%Y2, %B3) <{contracted_indices = ["P"]}>
      : (!xern.tensor<[<"M", 16>, <"P", 16>], f32>, !xern.tensor<[<"P", 16>, <"Q", 16>], f32>)
      -> !xern.tensor<[<"M", 16>, <"Q", 16>], f32>
  %Y3 = "xern.add"(%C3, %D3)
      : (!xern.tensor<[<"M", 16>, <"Q", 16>], f32>, !xern.tensor<[<"M", 16>, <"Q", 16>], f32>)
      -> !xern.tensor<[<"M", 16>, <"Q", 16>], f32>
  "xern.return"(%Y3) : (!xern.tensor<[<"M", 16>, <"Q", 16>], f32>) -> ()
}) : () -> ()
