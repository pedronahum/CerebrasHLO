// A 64x64 f32 matmul in Xern MLIR (generic op form) at the interception
// point (DESIGN.md §10) — a standalone xern.contract. With
// --xern-to-fabric='gemm-grid=8' the front door emits it on an 8x8 PE
// rectangle running the SUMMA spatial GEMM template, instead of a scalar
// single-PE kernel.
"xern.kernel"() <{sym_name = "matmul"}> ({
^entry(%A: !xern.tensor<[<"M", 64>, <"K", 64>], f32>,
       %B: !xern.tensor<[<"K", 64>, <"N", 64>], f32>):
  %C = "xern.contract"(%A, %B) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 64>, <"K", 64>], f32>,
         !xern.tensor<[<"K", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  "xern.return"(%C) : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>) -> ()
}) : () -> ()
