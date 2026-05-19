// RUN: cerebras-hlo-opt --xern-to-fabric --verify-diagnostics %s
//
// A `xern.concatenate` along a middle dimension is a typed error — @concat
// joins along the first (row stack) or last (per-row) dimension only.

"xern.kernel"() <{sym_name = "join"}> ({
^entry(%A: !xern.tensor<[<"B", 2>, <"T", 4>, <"D", 8>], f32>,
       %C: !xern.tensor<[<"B", 2>, <"T", 4>, <"D", 8>], f32>):
  // expected-error @+1 {{unsupported xern.concatenate}}
  %y = "xern.concatenate"(%A, %C) <{dimension = 1 : i64}>
      : (!xern.tensor<[<"B", 2>, <"T", 4>, <"D", 8>], f32>,
         !xern.tensor<[<"B", 2>, <"T", 4>, <"D", 8>], f32>)
      -> !xern.tensor<[<"B", 2>, <"T2", 8>, <"D", 8>], f32>
  "xern.return"(%y)
      : (!xern.tensor<[<"B", 2>, <"T2", 8>, <"D", 8>], f32>) -> ()
}) : () -> ()
