// Small-LLaMA FFN at (M=64, D=128, 4D=512), bf16. Overflowed at P=4
// (per-PE Kt_max × Nt_max = 4096 > 2048 ceiling). At P=16 per-PE drops to
// 8 × 32 = 256 — easily fits. Drives `bench/p_sweep_distributed.sh`-style
// validation through the full emitter.
"xern.kernel"() <{sym_name = "ffn_M64_D128_H512_bf16"}> ({
^entry(%A: !xern.tensor<[<"M", 64>, <"D", 128>], bf16>,
       %B0: !xern.tensor<[<"D", 128>, <"H", 512>], bf16>,
       %B1: !xern.tensor<[<"H", 512>, <"D", 128>], bf16>,
       %R:  !xern.tensor<[<"M", 64>, <"D", 128>], bf16>):
  %C0 = "xern.contract"(%A, %B0) <{contracted_indices = ["D"]}>
      : (!xern.tensor<[<"M", 64>, <"D", 128>], bf16>,
         !xern.tensor<[<"D", 128>, <"H", 512>], bf16>)
      -> !xern.tensor<[<"M", 64>, <"H", 512>], bf16>
  %Y0 = "xern.gelu"(%C0)
      : (!xern.tensor<[<"M", 64>, <"H", 512>], bf16>)
      -> !xern.tensor<[<"M", 64>, <"H", 512>], bf16>
  %C1 = "xern.contract"(%Y0, %B1) <{contracted_indices = ["H"]}>
      : (!xern.tensor<[<"M", 64>, <"H", 512>], bf16>,
         !xern.tensor<[<"H", 512>, <"D", 128>], bf16>)
      -> !xern.tensor<[<"M", 64>, <"D", 128>], bf16>
  %Y = "xern.add"(%C1, %R)
      : (!xern.tensor<[<"M", 64>, <"D", 128>], bf16>,
         !xern.tensor<[<"M", 64>, <"D", 128>], bf16>)
      -> !xern.tensor<[<"M", 64>, <"D", 128>], bf16>
  "xern.return"(%Y) : (!xern.tensor<[<"M", 64>, <"D", 128>], bf16>) -> ()
}) : () -> ()
