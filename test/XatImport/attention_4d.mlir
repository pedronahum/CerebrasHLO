// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// xat ingestion stage 2 — 4-D attention. XERN's forward attention kernel is
// the decomposed triple on 4-D [Batch,Seq,Heads,HeadDim] tensors. Attention
// is independent per (batch x head); in a [B,S,H,D] layout a (batch,head)
// slice is strided, so the front door emits a Batch*Heads-PE strip and tags
// the kernel `xat.batch_heads` — the host transposes the inputs to a
// contiguous [B,H,S,D] batch before the slab distribute.

// CHECK: fabric.program
// CHECK: fabric.rect shape [4, 1]
// CHECK: fabric.kernel @attention(%0, %1, %2) {scale = 1.000000e+00 : f32, xat.batch_heads = array<i64: 2, 2>} : (!fabric.dtensor<f32, [16, 4]>, !fabric.dtensor<f32, [16, 4]>, !fabric.dtensor<f32, [16, 4]>) -> !fabric.dtensor<f32, [16, 4]>
// CHECK: fabric.collect "Y"
"xern.kernel"() <{sym_name = "attn4d"}> ({
^entry(%Q: !xern.tensor<[<"B", 2>, <"T", 4>, <"H", 2>, <"D", 4>], f32>,
       %K: !xern.tensor<[<"B", 2>, <"KT", 4>, <"H", 2>, <"D", 4>], f32>,
       %V: !xern.tensor<[<"B", 2>, <"KT", 4>, <"H", 2>, <"D", 4>], f32>):
  %qk = "xat.qk_contract"(%Q, %K) <{scale = 1.000000e+00 : f32}>
      : (!xern.tensor<[<"B", 2>, <"T", 4>, <"H", 2>, <"D", 4>], f32>,
         !xern.tensor<[<"B", 2>, <"KT", 4>, <"H", 2>, <"D", 4>], f32>)
      -> !xern.tensor<[<"B", 2>, <"T", 4>, <"H", 2>, <"KT", 4>], f32>
  %sm = "xat.softmax_reduce"(%qk) <{axis = -1 : i64}>
      : (!xern.tensor<[<"B", 2>, <"T", 4>, <"H", 2>, <"KT", 4>], f32>)
      -> !xern.tensor<[<"B", 2>, <"T", 4>, <"H", 2>, <"KT", 4>], f32>
  %o = "xat.sv_contract"(%sm, %V)
      : (!xern.tensor<[<"B", 2>, <"T", 4>, <"H", 2>, <"KT", 4>], f32>,
         !xern.tensor<[<"B", 2>, <"KT", 4>, <"H", 2>, <"D", 4>], f32>)
      -> !xern.tensor<[<"B", 2>, <"H", 2>, <"T", 4>, <"D", 4>], f32>
  "xern.return"(%o)
      : (!xern.tensor<[<"B", 2>, <"H", 2>, <"T", 4>, <"D", 4>], f32>) -> ()
}) : () -> ()
