"xern.kernel"() <{sym_name = "ffn_M128_D128_H512_f32"}> ({
^entry(%A: !xern.tensor<[<"M", 128>, <"D", 128>], f32>,
       %B0: !xern.tensor<[<"D", 128>, <"H", 512>], f32>,
       %B1: !xern.tensor<[<"H", 512>, <"D", 128>], f32>,
       %R:  !xern.tensor<[<"M", 128>, <"D", 128>], f32>):
  %C0 = "xern.contract"(%A, %B0) <{contracted_indices = ["D"]}>
      : (!xern.tensor<[<"M", 128>, <"D", 128>], f32>,
         !xern.tensor<[<"D", 128>, <"H", 512>], f32>)
      -> !xern.tensor<[<"M", 128>, <"H", 512>], f32>
  %Y0 = "xern.gelu"(%C0)
      : (!xern.tensor<[<"M", 128>, <"H", 512>], f32>)
      -> !xern.tensor<[<"M", 128>, <"H", 512>], f32>
  %C1 = "xern.contract"(%Y0, %B1) <{contracted_indices = ["H"]}>
      : (!xern.tensor<[<"M", 128>, <"H", 512>], f32>,
         !xern.tensor<[<"H", 512>, <"D", 128>], f32>)
      -> !xern.tensor<[<"M", 128>, <"D", 128>], f32>
  %Y = "xern.add"(%C1, %R)
      : (!xern.tensor<[<"M", 128>, <"D", 128>], f32>,
         !xern.tensor<[<"M", 128>, <"D", 128>], f32>)
      -> !xern.tensor<[<"M", 128>, <"D", 128>], f32>
  "xern.return"(%Y) : (!xern.tensor<[<"M", 128>, <"D", 128>], f32>) -> ()
}) : () -> ()
