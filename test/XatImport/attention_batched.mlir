// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// Batched attention (stage 1b). A fused xat attention whose operands carry a
// BatchHeads leading dimension > 1 is N independent 2-D attentions — one per
// (batch x head) slice. The front door emits it on a [T,1] PE strip: the
// generic 2-D collapse folds BatchHeads into the rows ([2,4,4] -> [8,4]) and
// the strip splits it back, so PE t computes slice t. No inter-PE routing.

// CHECK: fabric.program
// CHECK: fabric.rect shape [2, 1]
// CHECK: fabric.kernel @attention(%0, %1, %2) {scale = 1.000000e+00 : f32} : (!fabric.dtensor<f32, [8, 4]>, !fabric.dtensor<f32, [8, 4]>, !fabric.dtensor<f32, [8, 4]>) -> !fabric.dtensor<f32, [8, 4]>
// CHECK: fabric.collect "Y"
"xern.kernel"() <{sym_name = "attn"}> ({
^entry(%Q: !xern.tensor<[<"BH", 2>, <"S", 4>, <"D", 4>], f32>,
       %K: !xern.tensor<[<"BH", 2>, <"KS", 4>, <"D", 4>], f32>,
       %V: !xern.tensor<[<"BH", 2>, <"KS", 4>, <"D", 4>], f32>):
  %qk = "xat.qk_contract"(%Q, %K) <{scale = 1.000000e+00 : f32}>
      : (!xern.tensor<[<"BH", 2>, <"S", 4>, <"D", 4>], f32>,
         !xern.tensor<[<"BH", 2>, <"KS", 4>, <"D", 4>], f32>)
      -> !xern.tensor<[<"BH", 2>, <"S", 4>, <"KS", 4>], f32>
  %sm = "xat.softmax_reduce"(%qk) <{axis = -1 : i64}>
      : (!xern.tensor<[<"BH", 2>, <"S", 4>, <"KS", 4>], f32>)
      -> !xern.tensor<[<"BH", 2>, <"S", 4>, <"KS", 4>], f32>
  %o = "xat.sv_contract"(%sm, %V)
      : (!xern.tensor<[<"BH", 2>, <"S", 4>, <"KS", 4>], f32>,
         !xern.tensor<[<"BH", 2>, <"KS", 4>, <"D", 4>], f32>)
      -> !xern.tensor<[<"BH", 2>, <"S", 4>, <"D", 4>], f32>
  "xern.return"(%o) : (!xern.tensor<[<"BH", 2>, <"S", 4>, <"D", 4>], f32>) -> ()
}) : () -> ()
