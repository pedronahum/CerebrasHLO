// RUN: cerebras-hlo-opt --xern-to-fabric --verify-diagnostics %s
//
// @gemm contracts operand 0's *trailing* index against operand 1's *leading*
// index. A contraction over operand 0's leading index (the weight-gradient
// matmul of a backward pass) is not that shape — a typed error, not a silent
// miscompile.

"xern.kernel"() <{sym_name = "k"}> ({
^entry(%A: !xern.tensor<[<"K", 4>, <"M", 8>], f32>,
       %B: !xern.tensor<[<"K", 4>, <"N", 8>], f32>):
  // expected-error @+1 {{unsupported xern.contract}}
  %c = "xern.contract"(%A, %B) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"K", 4>, <"M", 8>], f32>,
         !xern.tensor<[<"K", 4>, <"N", 8>], f32>)
      -> !xern.tensor<[<"M", 8>, <"N", 8>], f32>
  "xern.return"(%c) : (!xern.tensor<[<"M", 8>, <"N", 8>], f32>) -> ()
}) : () -> ()
