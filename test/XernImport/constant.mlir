// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// `xern.constant` handling. The WSE has no device-resident constant — on
// Cerebras, weights stream from the host (DESIGN.md §10) — so a compile-time
// constant lowers the same way as a graph input: a host-ingest `fabric.dist`,
// named k0, k1, ... to keep it distinct from the g-named graph inputs. Its
// value is recorded on the program as `xern.host_constants` so the host
// boundary stays auditable.

// CHECK: fabric.program
// CHECK-SAME: xern.host_constants = {k0 = dense<1.000000e+00> : tensor<4x4xf32>}
// CHECK: fabric.dist "g0"
// CHECK: fabric.dist "k0"
// CHECK: fabric.kernel @add(%0, %1)
// CHECK: fabric.collect "Y"
"xern.kernel"() <{sym_name = "bias_add"}> ({
^entry(%X: !xern.tensor<[<"M", 4>, <"N", 4>], f32>):
  %C = "xern.constant"() <{value = dense<1.0> : tensor<4x4xf32>}>
      : () -> !xern.tensor<[<"M", 4>, <"N", 4>], f32>
  %Y = "xern.add"(%X, %C)
      : (!xern.tensor<[<"M", 4>, <"N", 4>], f32>,
         !xern.tensor<[<"M", 4>, <"N", 4>], f32>)
      -> !xern.tensor<[<"M", 4>, <"N", 4>], f32>
  "xern.return"(%Y) : (!xern.tensor<[<"M", 4>, <"N", 4>], f32>) -> ()
}) : () -> ()
