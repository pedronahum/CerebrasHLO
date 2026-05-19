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
