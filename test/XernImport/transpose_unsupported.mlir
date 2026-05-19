// RUN: cerebras-hlo-opt --xern-to-fabric --verify-diagnostics %s
//
// A `xern.transpose` whose `permutation` is not a valid permutation (here
// dimension 1 is repeated, dimension 0 never appears) is a typed error.
// N-D transposes are supported — the permutation itself must be valid.

"xern.kernel"() <{sym_name = "perm"}> ({
^entry(%X: !xern.tensor<[<"A", 4>, <"B", 8>], f32>):
  // expected-error @+1 {{unsupported xern.transpose}}
  %y = "xern.transpose"(%X) <{permutation = [1, 1]}>
      : (!xern.tensor<[<"A", 4>, <"B", 8>], f32>)
      -> !xern.tensor<[<"B", 8>, <"A", 4>], f32>
  "xern.return"(%y) : (!xern.tensor<[<"B", 8>, <"A", 4>], f32>) -> ()
}) : () -> ()
