// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// xat ingestion stage 2. `xat.fused_matmul` is a fused matmul + bias +
// activation; it lowers to the @linear kernel — `Y = activation(A @ W +
// bias)` — a 3-operand kernel (A, W, 1-D bias). The `activation_kind` is
// carried onto the fabric.kernel.

// CHECK: fabric.program
// CHECK: fabric.dist "g0" : <f32, [8, 4]>
// CHECK: fabric.dist "g1" : <f32, [4, 16]>
// CHECK: fabric.dist "g2" : <f32, [16]>
// CHECK: fabric.kernel @linear(%0, %1, %2) {activation = "none"} : (!fabric.dtensor<f32, [8, 4]>, !fabric.dtensor<f32, [4, 16]>, !fabric.dtensor<f32, [16]>) -> !fabric.dtensor<f32, [8, 16]>
// CHECK: fabric.collect "Y"
"xern.kernel"() <{sym_name = "fused_matmul"}> ({
^entry(%A: !xern.tensor<[<"Batch", 8>, <"K", 4>], f32>,
       %W: !xern.tensor<[<"K", 4>, <"N", 16>], f32>,
       %bias: !xern.tensor<[<"N", 16>], f32>):
  %y = "xat.fused_matmul"(%A, %W, %bias) <{activation_kind = "none"}>
      : (!xern.tensor<[<"Batch", 8>, <"K", 4>], f32>,
         !xern.tensor<[<"K", 4>, <"N", 16>], f32>,
         !xern.tensor<[<"N", 16>], f32>)
      -> !xern.tensor<[<"Batch", 8>, <"N", 16>], f32>
  "xern.return"(%y) : (!xern.tensor<[<"Batch", 8>, <"N", 16>], f32>) -> ()
}) : () -> ()
