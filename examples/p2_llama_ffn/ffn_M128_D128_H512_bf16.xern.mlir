// Auto-generated FFN expand-project at (M=128, D=128, 4D=512), bf16.
"xern.kernel"() <{sym_name = "ffn_M128_D128_H512_bf16"}> ({
^entry(%A: !xern.tensor<[<"M", 128>, <"D", 128>], bf16>,
       %B0: !xern.tensor<[<"D", 128>, <"H", 512>], bf16>,
       %B1: !xern.tensor<[<"H", 512>, <"D", 128>], bf16>,
       %R:  !xern.tensor<[<"M", 128>, <"D", 128>], bf16>):
  %C0 = "xern.contract"(%A, %B0) <{contracted_indices = ["D"]}>
      : (!xern.tensor<[<"M", 128>, <"D", 128>], bf16>,
         !xern.tensor<[<"D", 128>, <"H", 512>], bf16>)
      -> !xern.tensor<[<"M", 128>, <"H", 512>], bf16>
  %Y0 = "xern.gelu"(%C0)
      : (!xern.tensor<[<"M", 128>, <"H", 512>], bf16>)
      -> !xern.tensor<[<"M", 128>, <"H", 512>], bf16>
  %C1 = "xern.contract"(%Y0, %B1) <{contracted_indices = ["H"]}>
      : (!xern.tensor<[<"M", 128>, <"H", 512>], bf16>,
         !xern.tensor<[<"H", 512>, <"D", 128>], bf16>)
      -> !xern.tensor<[<"M", 128>, <"D", 128>], bf16>
  %Y = "xern.add"(%C1, %R)
      : (!xern.tensor<[<"M", 128>, <"D", 128>], bf16>,
         !xern.tensor<[<"M", 128>, <"D", 128>], bf16>)
      -> !xern.tensor<[<"M", 128>, <"D", 128>], bf16>
  "xern.return"(%Y) : (!xern.tensor<[<"M", 128>, <"D", 128>], bf16>) -> ()
}) : () -> ()
