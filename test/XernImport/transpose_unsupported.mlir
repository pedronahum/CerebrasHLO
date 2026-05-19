// RUN: cerebras-hlo-opt --xern-to-fabric --verify-diagnostics %s
//
// A `xern.transpose` of rank > 2 is a typed error — @transpose handles
// only a rank-2 matrix transpose (permutation [1, 0]).

"xern.kernel"() <{sym_name = "perm"}> ({
^entry(%X: !xern.tensor<[<"A", 2>, <"B", 4>, <"C", 8>], f32>):
  // expected-error @+1 {{unsupported xern.transpose — only a rank-2 transpose}}
  %y = "xern.transpose"(%X) <{permutation = [0, 2, 1]}>
      : (!xern.tensor<[<"A", 2>, <"B", 4>, <"C", 8>], f32>)
      -> !xern.tensor<[<"A", 2>, <"C", 8>, <"B", 4>], f32>
  "xern.return"(%y) : (!xern.tensor<[<"A", 2>, <"C", 8>, <"B", 4>], f32>) -> ()
}) : () -> ()
