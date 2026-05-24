"xern.kernel"() <{sym_name = "spatial_then_mul"}> ({
^entry(%A: !xern.tensor<[<"M", 64>, <"K", 64>], f32>,
       %B: !xern.tensor<[<"K", 64>, <"N", 64>], f32>,
       %D: !xern.tensor<[<"M", 64>, <"N", 64>], f32>):
  %C = "xern.contract"(%A, %B) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 64>, <"K", 64>], f32>,
         !xern.tensor<[<"K", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y = "xern.elementwise"(%C, %D) {op_kind = "mul"}
      : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>,
         !xern.tensor<[<"M", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  "xern.return"(%Y) : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>) -> ()
}) : () -> ()
