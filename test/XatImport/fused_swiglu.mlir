// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// xat ingestion stage 2. `xat.fused_swiglu` is a fused SwiGLU feed-forward;
// it lowers to the @swiglu kernel — a 4-operand kernel (X and three weight
// matrices) computing Y = (silu(X @ W_gate) * (X @ W_up)) @ W_down.

// CHECK: fabric.program
// CHECK: fabric.dist "g0" : <f32, [8, 4]>
// CHECK: fabric.dist "g1" : <f32, [4, 16]>
// CHECK: fabric.dist "g2" : <f32, [4, 16]>
// CHECK: fabric.dist "g3" : <f32, [16, 4]>
// CHECK: fabric.kernel @swiglu(%0, %1, %2, %3) : (!fabric.dtensor<f32, [8, 4]>, !fabric.dtensor<f32, [4, 16]>, !fabric.dtensor<f32, [4, 16]>, !fabric.dtensor<f32, [16, 4]>) -> !fabric.dtensor<f32, [8, 4]>
// CHECK: fabric.collect "Y"
"xern.kernel"() <{sym_name = "swiglu"}> ({
^entry(%x:  !xern.tensor<[<"B", 8>, <"H", 4>], f32>,
       %wg: !xern.tensor<[<"H", 4>, <"I", 16>], f32>,
       %wu: !xern.tensor<[<"H", 4>, <"I", 16>], f32>,
       %wd: !xern.tensor<[<"I", 16>, <"Hout", 4>], f32>):
  %y = "xat.fused_swiglu"(%x, %wg, %wu, %wd)
      : (!xern.tensor<[<"B", 8>, <"H", 4>], f32>,
         !xern.tensor<[<"H", 4>, <"I", 16>], f32>,
         !xern.tensor<[<"H", 4>, <"I", 16>], f32>,
         !xern.tensor<[<"I", 16>, <"Hout", 4>], f32>)
      -> !xern.tensor<[<"B", 8>, <"Hout", 4>], f32>
  "xern.return"(%y) : (!xern.tensor<[<"B", 8>, <"Hout", 4>], f32>) -> ()
}) : () -> ()
