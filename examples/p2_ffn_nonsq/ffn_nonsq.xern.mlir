// Non-square multi-stage FFN — TWO gemms fused in one slice-3 dispatch.
//
//   stage 0 (expand):  C0 = A @ B0    shape (M, K_0=D)  @ (K_0=D, N_0=4D)
//                      Y0 = gelu(C0)                    -> (M, 4D)
//   stage 1 (project): C1 = Y0 @ B1   shape (M, K_1=4D) @ (K_1=4D, N_1=D)
//                      Y  = C1 + R                      -> (M, D)
//
// Demonstrates the multi-stage non-square chain — Kt_<i> / Nt_<i> per
// stage threaded through the kernel via the running B_off / D_off
// offsets. M=64, D=64, 4D=256, P=4 -> per-stage (Mt, Kt_i, Nt_i):
//   stage 0: (16, 16, 64), stage 1: (16, 64, 16).
"xern.kernel"() <{sym_name = "ffn_nonsq"}> ({
^entry(%A: !xern.tensor<[<"M", 64>, <"D", 64>], f32>,
       %B0: !xern.tensor<[<"D", 64>, <"H", 256>], f32>,
       %B1: !xern.tensor<[<"H", 256>, <"D", 64>], f32>,
       %R:  !xern.tensor<[<"M", 64>, <"D", 64>], f32>):
  %C0 = "xern.contract"(%A, %B0) <{contracted_indices = ["D"]}>
      : (!xern.tensor<[<"M", 64>, <"D", 64>], f32>,
         !xern.tensor<[<"D", 64>, <"H", 256>], f32>)
      -> !xern.tensor<[<"M", 64>, <"H", 256>], f32>
  %Y0 = "xern.gelu"(%C0)
      : (!xern.tensor<[<"M", 64>, <"H", 256>], f32>)
      -> !xern.tensor<[<"M", 64>, <"H", 256>], f32>
  %C1 = "xern.contract"(%Y0, %B1) <{contracted_indices = ["H"]}>
      : (!xern.tensor<[<"M", 64>, <"H", 256>], f32>,
         !xern.tensor<[<"H", 256>, <"D", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"D", 64>], f32>
  %Y = "xern.add"(%C1, %R)
      : (!xern.tensor<[<"M", 64>, <"D", 64>], f32>,
         !xern.tensor<[<"M", 64>, <"D", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"D", 64>], f32>
  "xern.return"(%Y) : (!xern.tensor<[<"M", 64>, <"D", 64>], f32>) -> ()
}) : () -> ()
