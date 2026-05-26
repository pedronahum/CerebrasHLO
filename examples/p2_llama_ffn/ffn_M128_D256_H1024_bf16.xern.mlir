// Mid-LLaMA FFN at (M=128, D=256, 4D=1024), bf16. Previously overflowed
// at P=8 (per-PE Kt_max × Nt_max = 4096 > 2048 ceiling). At P=16 per-PE
// drops to 16 × 64 = 1024 — fits with headroom to spare. Largest FFN
// shape the slice-3 substrate has compiled to date.
"xern.kernel"() <{sym_name = "ffn_M128_D256_H1024_bf16"}> ({
^entry(%A: !xern.tensor<[<"M", 128>, <"D", 256>], bf16>,
       %B0: !xern.tensor<[<"D", 256>, <"H", 1024>], bf16>,
       %B1: !xern.tensor<[<"H", 1024>, <"D", 256>], bf16>,
       %R:  !xern.tensor<[<"M", 128>, <"D", 256>], bf16>):
  %C0 = "xern.contract"(%A, %B0) <{contracted_indices = ["D"]}>
      : (!xern.tensor<[<"M", 128>, <"D", 256>], bf16>,
         !xern.tensor<[<"D", 256>, <"H", 1024>], bf16>)
      -> !xern.tensor<[<"M", 128>, <"H", 1024>], bf16>
  %Y0 = "xern.gelu"(%C0)
      : (!xern.tensor<[<"M", 128>, <"H", 1024>], bf16>)
      -> !xern.tensor<[<"M", 128>, <"H", 1024>], bf16>
  %C1 = "xern.contract"(%Y0, %B1) <{contracted_indices = ["H"]}>
      : (!xern.tensor<[<"M", 128>, <"H", 1024>], bf16>,
         !xern.tensor<[<"H", 1024>, <"D", 256>], bf16>)
      -> !xern.tensor<[<"M", 128>, <"D", 256>], bf16>
  %Y = "xern.add"(%C1, %R)
      : (!xern.tensor<[<"M", 128>, <"D", 256>], bf16>,
         !xern.tensor<[<"M", 128>, <"D", 256>], bf16>)
      -> !xern.tensor<[<"M", 128>, <"D", 256>], bf16>
  "xern.return"(%Y) : (!xern.tensor<[<"M", 128>, <"D", 256>], bf16>) -> ()
}) : () -> ()
