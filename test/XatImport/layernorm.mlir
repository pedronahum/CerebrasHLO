// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// xat ingestion stage 2. `xat.layernorm_reduce` lowers to the @layernorm
// kernel — a 3-operand norm (X, gamma, beta). The norm is per-row, so a 3-D
// [BatchHeads,Seq,FeatureDim] input collapses to [BatchHeads*Seq,FeatureDim]
// just like any elementwise/row op; the `epsilon` attribute is carried onto
// the kernel as `eps`.

// CHECK: fabric.program
// CHECK: fabric.dist "g0" : <f32, [8, 8]>
// CHECK: fabric.dist "g1" : <f32, [8]>
// CHECK: fabric.dist "g2" : <f32, [8]>
// CHECK: fabric.kernel @layernorm(%0, %1, %2) {eps = 9.99999974E-6 : f32} : (!fabric.dtensor<f32, [8, 8]>, !fabric.dtensor<f32, [8]>, !fabric.dtensor<f32, [8]>) -> !fabric.dtensor<f32, [8, 8]>
// CHECK: fabric.collect "Y"
"xern.kernel"() <{sym_name = "layer_norm"}> ({
^entry(%X: !xern.tensor<[<"BH", 2>, <"S", 4>, <"FD", 8>], f32>,
       %gamma: !xern.tensor<[<"FD", 8>], f32>,
       %beta: !xern.tensor<[<"FD", 8>], f32>):
  %y = "xat.layernorm_reduce"(%X, %gamma, %beta) <{epsilon = 9.99999974E-6 : f32}>
      : (!xern.tensor<[<"BH", 2>, <"S", 4>, <"FD", 8>], f32>,
         !xern.tensor<[<"FD", 8>], f32>, !xern.tensor<[<"FD", 8>], f32>)
      -> !xern.tensor<[<"BH", 2>, <"S", 4>, <"FD", 8>], f32>
  "xern.return"(%y)
      : (!xern.tensor<[<"BH", 2>, <"S", 4>, <"FD", 8>], f32>) -> ()
}) : () -> ()
