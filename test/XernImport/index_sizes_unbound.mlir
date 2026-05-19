// RUN: cerebras-hlo-opt --xern-to-fabric --verify-diagnostics %s
//
// A shape-polymorphic dump with no `--index-sizes` is a typed error — a CSL
// kernel is fixed-size, so a dynamic index has no concrete size to emit. The
// error names the unbound indices and the flag that binds them.

// expected-error @+1 {{the dump is shape-polymorphic — no concrete size for tensor indices 'M', 'K', 'N'}}
"xern.kernel"() <{sym_name = "matmul"}> ({
^entry(%A: !xern.tensor<[<"M", -1>, <"K", -1>], f32>,
       %B: !xern.tensor<[<"K", -1>, <"N", -1>], f32>):
  %C = "xern.contract"(%A, %B) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", -1>, <"K", -1>], f32>,
         !xern.tensor<[<"K", -1>, <"N", -1>], f32>)
      -> !xern.tensor<[<"M", -1>, <"N", -1>], f32>
  "xern.return"(%C) : (!xern.tensor<[<"M", -1>, <"N", -1>], f32>) -> ()
}) : () -> ()
