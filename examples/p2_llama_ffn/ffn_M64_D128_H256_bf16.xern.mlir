"xern.kernel"() <{sym_name = "ffn_M64_D128_H256_bf16"}> ({
^entry(%A: !xern.tensor<[<"M", 64>, <"D", 128>], bf16>,
       %B0: !xern.tensor<[<"D", 128>, <"H", 256>], bf16>,
       %B1: !xern.tensor<[<"H", 256>, <"D", 128>], bf16>,
       %R:  !xern.tensor<[<"M", 64>, <"D", 128>], bf16>):
  %C0 = "xern.contract"(%A, %B0) <{contracted_indices = ["D"]}>
      : (!xern.tensor<[<"M", 64>, <"D", 128>], bf16>,
         !xern.tensor<[<"D", 128>, <"H", 256>], bf16>)
      -> !xern.tensor<[<"M", 64>, <"H", 256>], bf16>
  %Y0 = "xern.gelu"(%C0)
      : (!xern.tensor<[<"M", 64>, <"H", 256>], bf16>)
      -> !xern.tensor<[<"M", 64>, <"H", 256>], bf16>
  %C1 = "xern.contract"(%Y0, %B1) <{contracted_indices = ["H"]}>
      : (!xern.tensor<[<"M", 64>, <"H", 256>], bf16>,
         !xern.tensor<[<"H", 256>, <"D", 128>], bf16>)
      -> !xern.tensor<[<"M", 64>, <"D", 128>], bf16>
  %Y = "xern.add"(%C1, %R)
      : (!xern.tensor<[<"M", 64>, <"D", 128>], bf16>,
         !xern.tensor<[<"M", 64>, <"D", 128>], bf16>)
      -> !xern.tensor<[<"M", 64>, <"D", 128>], bf16>
  "xern.return"(%Y) : (!xern.tensor<[<"M", 64>, <"D", 128>], bf16>) -> ()
}) : () -> ()
