// RUN: cerebras-hlo-opt --xern-to-fabric --verify-diagnostics %s
//
// A `xern.reduce` whose kind has no kernel is a typed error. sum/mean/max/
// min (rank-reducing) and softmax (shape-preserving) are supported; kind 7
// here is `cumsum`, which has no kernel.

"xern.kernel"() <{sym_name = "scan"}> ({
^entry(%X: !xern.tensor<[<"T", 4>, <"N", 4>], f32>):
  // expected-error @+1 {{unsupported xern.reduce}}
  %y = "xern.reduce"(%X) <{kind = 7 : i32, over_indices = ["N"]}>
      : (!xern.tensor<[<"T", 4>, <"N", 4>], f32>)
      -> !xern.tensor<[<"T", 4>, <"N", 4>], f32>
  "xern.return"(%y) : (!xern.tensor<[<"T", 4>, <"N", 4>], f32>) -> ()
}) : () -> ()
