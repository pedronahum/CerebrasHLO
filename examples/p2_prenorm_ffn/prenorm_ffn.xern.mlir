// CerebrasHLO pre-norm FFN (DESIGN.md §17.5 slice 3).
//
// A transformer pre-norm FFN block as ONE slice-3 chain:
//   xn = rmsnorm(x, g_pre)
//   h  = xn @ W1
//   a  = gelu(h)        (SiLU-approx variant)
//   y  = a  @ W2
//   z  = y + r          (residual)
//
// Front door emits 5 rects + 4 relayouts (leading [1,1] @rmsnorm +
// the standard 2N=4 gemm/consumer pairs). With --prefer-distributed
// the emitter strips the leading rmsnorm into pre_op_kind=6 and
// dispatches the rest as a 2-stage chain; the pre-norm runs in place
// on A_tile via the same mpi_x.broadcast reduction the post-op
// rmsnorm uses. The whole block stays cliff-sharded — no gather,
// no scatter, no inter-block route.
"xern.kernel"() <{sym_name = "prenorm_ffn"}> ({
^entry(%X:  !xern.tensor<[<"T", 64>, <"D", 64>], f32>,
       %G:  !xern.tensor<[<"D", 64>], f32>,
       %W1: !xern.tensor<[<"D", 64>, <"H", 64>], f32>,
       %W2: !xern.tensor<[<"H", 64>, <"E", 64>], f32>,
       %R:  !xern.tensor<[<"T", 64>, <"E", 64>], f32>):
  %XN = "xern.rmsnorm"(%X, %G)
      : (!xern.tensor<[<"T", 64>, <"D", 64>], f32>,
         !xern.tensor<[<"D", 64>], f32>)
      -> !xern.tensor<[<"T", 64>, <"D", 64>], f32>
  %H = "xern.contract"(%XN, %W1) <{contracted_indices = ["D"]}>
      : (!xern.tensor<[<"T", 64>, <"D", 64>], f32>,
         !xern.tensor<[<"D", 64>, <"H", 64>], f32>)
      -> !xern.tensor<[<"T", 64>, <"H", 64>], f32>
  %A = "xern.gelu"(%H)
      : (!xern.tensor<[<"T", 64>, <"H", 64>], f32>)
      -> !xern.tensor<[<"T", 64>, <"H", 64>], f32>
  %Y = "xern.contract"(%A, %W2) <{contracted_indices = ["H"]}>
      : (!xern.tensor<[<"T", 64>, <"H", 64>], f32>,
         !xern.tensor<[<"H", 64>, <"E", 64>], f32>)
      -> !xern.tensor<[<"T", 64>, <"E", 64>], f32>
  %Z = "xern.add"(%Y, %R)
      : (!xern.tensor<[<"T", 64>, <"E", 64>], f32>,
         !xern.tensor<[<"T", 64>, <"E", 64>], f32>)
      -> !xern.tensor<[<"T", 64>, <"E", 64>], f32>
  "xern.return"(%Z) : (!xern.tensor<[<"T", 64>, <"E", 64>], f32>) -> ()
}) : () -> ()
