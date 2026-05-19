// RUN: cerebras-hlo-opt --xern-to-fabric --verify-diagnostics %s
//
// A `xern.unary` whose `op_kind` has no kernel template is a typed error —
// `gelu` is the only activation with a kernel today.

"xern.kernel"() <{sym_name = "activate"}> ({
^entry(%X: !xern.tensor<[<"M", 4>, <"N", 4>], f32>):
  // expected-error @+1 {{unsupported xern.unary op_kind 'relu'}}
  %y = "xern.unary"(%X) <{op_kind = "relu"}>
      : (!xern.tensor<[<"M", 4>, <"N", 4>], f32>)
      -> !xern.tensor<[<"M", 4>, <"N", 4>], f32>
  "xern.return"(%y) : (!xern.tensor<[<"M", 4>, <"N", 4>], f32>) -> ()
}) : () -> ()
