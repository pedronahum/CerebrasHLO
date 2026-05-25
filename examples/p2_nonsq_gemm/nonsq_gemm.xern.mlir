// Non-square single-stage gemm + add (slice-3 stays-distributed).
// Shapes: A = (M=64, K=64), B = (K=64, N=256), C = (M=64, N=256).
// Demonstrates the slice-3 emitter relaxing the M==K==N constraint
// (DESIGN.md §17.5 slice 3 — kernel already supports Kt != Nt in
// pe_distributed.csl's SUMMA / compute inner loop).
"xern.kernel"() <{sym_name = "nonsq_gemm_add"}> ({
^entry(%A: !xern.tensor<[<"M", 64>, <"K", 64>], f32>,
       %B: !xern.tensor<[<"K", 64>, <"N", 256>], f32>,
       %D: !xern.tensor<[<"M", 64>, <"N", 256>], f32>):
  %C = "xern.contract"(%A, %B) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 64>, <"K", 64>], f32>,
         !xern.tensor<[<"K", 64>, <"N", 256>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 256>], f32>
  %Y = "xern.add"(%C, %D)
      : (!xern.tensor<[<"M", 64>, <"N", 256>], f32>,
         !xern.tensor<[<"M", 64>, <"N", 256>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 256>], f32>
  "xern.return"(%Y) : (!xern.tensor<[<"M", 64>, <"N", 256>], f32>) -> ()
}) : () -> ()
