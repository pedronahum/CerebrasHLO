// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// xat ingestion stage 2 — masked attention. `xat.fused_attention_masked`
// collapses to the @attention kernel: Q/K/V are operands 0..2; the explicit
// i1 mask / f32 bias operands are redundant for `mask_pattern = "causal"`
// (the only pattern supported) and are dropped, and only result #0 — the
// attention output — is used. The kernel carries a `causal` flag so the
// emitter masks scores where the key index exceeds the query index.

// CHECK: fabric.program
// CHECK: fabric.dist "g0"
// CHECK-NOT: xat.
// CHECK: fabric.kernel @attention(%0, %1, %2) {causal, scale = 1.000000e+00 : f32} : (!fabric.dtensor<f32, [8, 4]>, !fabric.dtensor<f32, [8, 4]>, !fabric.dtensor<f32, [8, 4]>) -> !fabric.dtensor<f32, [8, 4]>
// CHECK: fabric.collect "Y"
"xern.kernel"() <{sym_name = "masked_attn"}> ({
^entry(%Q: !xern.tensor<[<"BH", 1>, <"S", 8>, <"D", 4>], f32>,
       %K: !xern.tensor<[<"BH", 1>, <"KS", 8>, <"D", 4>], f32>,
       %V: !xern.tensor<[<"BH", 1>, <"KS", 8>, <"D", 4>], f32>,
       %mask: !xern.tensor<[<"BH", 1>, <"S", 8>, <"KS", 8>], i1>,
       %bias: !xern.tensor<[<"BH", 1>, <"S", 8>, <"KS", 8>], f32>):
  %r:3 = "xat.fused_attention_masked"(%Q, %K, %V, %mask, %bias)
      <{scale = 1.000000e+00 : f32}> {mask_pattern = "causal"}
      : (!xern.tensor<[<"BH", 1>, <"S", 8>, <"D", 4>], f32>,
         !xern.tensor<[<"BH", 1>, <"KS", 8>, <"D", 4>], f32>,
         !xern.tensor<[<"BH", 1>, <"KS", 8>, <"D", 4>], f32>,
         !xern.tensor<[<"BH", 1>, <"S", 8>, <"KS", 8>], i1>,
         !xern.tensor<[<"BH", 1>, <"S", 8>, <"KS", 8>], f32>)
      -> (!xern.tensor<[<"BH", 1>, <"S", 8>, <"D", 4>], f32>,
          !xern.tensor<[<"BH", 1>, <"S", 8>], f32>,
          !xern.tensor<[<"BH", 1>, <"S", 8>], f32>)
  "xern.return"(%r#0) : (!xern.tensor<[<"BH", 1>, <"S", 8>, <"D", 4>], f32>) -> ()
}) : () -> ()
