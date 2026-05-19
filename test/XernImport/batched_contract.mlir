// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// A batched matmul. A transformer activation is N-D — `[Batch, Seq, Dim]` —
// but a CSL kernel is 2-D. A `xern.contract` against a 2-D weight is a 2-D
// gemm with the activation's leading (batch) dimensions collapsed into the
// gemm M: `[Batch,Seq,Dim] @ [Dim,Hidden]` lowers to `[Batch*Seq,Dim] @
// [Dim,Hidden]`. The element order is row-major either way — a free reshape.

// CHECK: fabric.program
// x [Batch=2, Seq=4, Dim=4] collapses to [8, 4].
// CHECK: fabric.dist "g0" : <f32, [8, 4]>
// CHECK: fabric.dist "g1" : <f32, [4, 16]>
// CHECK: fabric.kernel @gemm(%0, %1) : (!fabric.dtensor<f32, [8, 4]>, !fabric.dtensor<f32, [4, 16]>) -> !fabric.dtensor<f32, [8, 16]>
// CHECK: fabric.collect "Y"
"xern.kernel"() <{sym_name = "column_parallel"}> ({
^entry(%x: !xern.tensor<[<"Batch", 2>, <"Seq", 4>, <"Dim", 4>], f32>,
       %W: !xern.tensor<[<"Dim", 4>, <"Hidden", 16>], f32>):
  %h = "xern.contract"(%x, %W) <{contracted_indices = ["Dim"]}>
      : (!xern.tensor<[<"Batch", 2>, <"Seq", 4>, <"Dim", 4>], f32>,
         !xern.tensor<[<"Dim", 4>, <"Hidden", 16>], f32>)
      -> !xern.tensor<[<"Batch", 2>, <"Seq", 4>, <"Hidden", 16>], f32>
  "xern.return"(%h)
      : (!xern.tensor<[<"Batch", 2>, <"Seq", 4>, <"Hidden", 16>], f32>) -> ()
}) : () -> ()
