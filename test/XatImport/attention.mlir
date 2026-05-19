// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// xat ingestion (DESIGN.md §10). XERN's `xat-decompose` pass runs before the
// interception point, so a real attention dump arrives as the `xat` dialect:
// a `xat.quantize` (KV-cache quantize) plus a `xat.qk_contract ->
// xat.softmax_reduce -> xat.sv_contract` triple. The front door folds the
// quantize to identity (the device is f32) and fuses the triple into the
// @attention kernel, carrying the QK^T `scale`. With BatchHeads = 1 the 3-D
// [BatchHeads,Seq,HeadDim] tensors collapse to plain 2-D attention.

// CHECK: fabric.program
// CHECK: fabric.dist "g0"
// CHECK: fabric.dist "g1"
// CHECK: fabric.dist "g2"
// CHECK-NOT: xat.
// CHECK: fabric.kernel @attention(%0, %1, %2) {scale = 1.250000e-01 : f32} : (!fabric.dtensor<f32, [4, 4]>, !fabric.dtensor<f32, [4, 4]>, !fabric.dtensor<f32, [4, 4]>) -> !fabric.dtensor<f32, [4, 4]>
// CHECK: fabric.collect "Y"
"xern.kernel"() <{sym_name = "attn"}> ({
^entry(%Q: !xern.tensor<[<"BH", 1>, <"S", 4>, <"D", 4>], f32>,
       %K: !xern.tensor<[<"BH", 1>, <"KS", 4>, <"D", 4>], f32>,
       %V: !xern.tensor<[<"BH", 1>, <"KS", 4>, <"D", 4>], f32>):
  %kq = "xat.quantize"(%K) <{target_dtype = "bf16"}>
      : (!xern.tensor<[<"BH", 1>, <"KS", 4>, <"D", 4>], f32>)
      -> !xern.tensor<[<"BH", 1>, <"KS", 4>, <"D", 4>], f32>
  %qk = "xat.qk_contract"(%Q, %kq) <{scale = 1.250000e-01 : f32}>
      : (!xern.tensor<[<"BH", 1>, <"S", 4>, <"D", 4>], f32>,
         !xern.tensor<[<"BH", 1>, <"KS", 4>, <"D", 4>], f32>)
      -> !xern.tensor<[<"BH", 1>, <"S", 4>, <"KS", 4>], f32>
  %sm = "xat.softmax_reduce"(%qk) <{axis = -1 : i64}>
      : (!xern.tensor<[<"BH", 1>, <"S", 4>, <"KS", 4>], f32>)
      -> !xern.tensor<[<"BH", 1>, <"S", 4>, <"KS", 4>], f32>
  %o = "xat.sv_contract"(%sm, %V)
      : (!xern.tensor<[<"BH", 1>, <"S", 4>, <"KS", 4>], f32>,
         !xern.tensor<[<"BH", 1>, <"KS", 4>, <"D", 4>], f32>)
      -> !xern.tensor<[<"BH", 1>, <"S", 4>, <"D", 4>], f32>
  "xern.return"(%o) : (!xern.tensor<[<"BH", 1>, <"S", 4>, <"D", 4>], f32>) -> ()
}) : () -> ()
