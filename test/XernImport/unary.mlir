// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// The P2 front door handles `xern.unary` — XERN emits an activation as a
// single `xern.unary` op tagged with an `op_kind`, not a distinct op per
// activation. The importer dispatches on `op_kind`: `gelu` lowers to @gelu.

// CHECK: fabric.program
// CHECK: fabric.dist "g0"
// CHECK: fabric.kernel @gelu(%0) : (!fabric.dtensor<f32, [4, 4]>) -> !fabric.dtensor<f32, [4, 4]>
// CHECK: fabric.collect "Y"
"xern.kernel"() <{sym_name = "activate"}> ({
^entry(%X: !xern.tensor<[<"M", 4>, <"N", 4>], f32>):
  %y = "xern.unary"(%X) <{op_kind = "gelu"}>
      : (!xern.tensor<[<"M", 4>, <"N", 4>], f32>)
      -> !xern.tensor<[<"M", 4>, <"N", 4>], f32>
  "xern.return"(%y) : (!xern.tensor<[<"M", 4>, <"N", 4>], f32>) -> ()
}) : () -> ()
