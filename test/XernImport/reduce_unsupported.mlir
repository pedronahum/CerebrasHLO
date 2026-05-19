// RUN: cerebras-hlo-opt --xern-to-fabric --verify-diagnostics %s
//
// A `xern.reduce` that is not a shape-preserving softmax is a typed error —
// @softmax is the only reduction kernel today (kind 0 here is `sum`, which
// also drops the reduced index from the result type).

"xern.kernel"() <{sym_name = "pool"}> ({
^entry(%X: !xern.tensor<[<"T", 4>, <"N", 4>], f32>):
  // expected-error @+1 {{unsupported xern.reduce — only a shape-preserving softmax}}
  %y = "xern.reduce"(%X) <{kind = 0 : i32, over_indices = ["N"]}>
      : (!xern.tensor<[<"T", 4>, <"N", 4>], f32>)
      -> !xern.tensor<[<"T", 4>], f32>
  "xern.return"(%y) : (!xern.tensor<[<"T", 4>], f32>) -> ()
}) : () -> ()
