"xern.kernel"() <{sym_name = "ffn"}> ({
^entry(%x: !xern.tensor<[<"M", 64>, <"K", 16>], f32>,
       %W1: !xern.tensor<[<"K", 16>, <"H", 32>], f32>,
       %W2: !xern.tensor<[<"H", 32>, <"N", 16>], f32>):
  %a = "xern.contract"(%x, %W1) <{contracted_indices = ["K"]}> : (!xern.tensor<[<"M", 64>, <"K", 16>], f32>, !xern.tensor<[<"K", 16>, <"H", 32>], f32>) -> !xern.tensor<[<"M", 64>, <"H", 32>], f32>
  %g = "xern.gelu"(%a) : (!xern.tensor<[<"M", 64>, <"H", 32>], f32>) -> !xern.tensor<[<"M", 64>, <"H", 32>], f32>
  %y = "xern.contract"(%g, %W2) <{contracted_indices = ["H"]}> : (!xern.tensor<[<"M", 64>, <"H", 32>], f32>, !xern.tensor<[<"H", 32>, <"N", 16>], f32>) -> !xern.tensor<[<"M", 64>, <"N", 16>], f32>
  "xern.return"(%y) : (!xern.tensor<[<"M", 64>, <"N", 16>], f32>) -> ()
}) : () -> ()
