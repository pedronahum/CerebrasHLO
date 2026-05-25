// Attention with the canonical 1/sqrt(d) softmax pre-scale plumbed
// through xern.reduce's `scale` attribute. The front-door propagates
// scale onto the @softmax fabric.kernel; the slice-3 chained emitter
// encodes it as `softmax_scale_q10 = round(scale * 1024)` in
// cslc_params. At head dim d=64, 1/sqrt(64) = 0.125 -> q10 = 128.
//
// Y = softmax(Q @ K^T * (1/sqrt(d))) @ V + R
"xern.kernel"() <{sym_name = "attention_scaled"}> ({
^entry(%Q:  !xern.tensor<[<"T",  64>, <"D",  64>], f32>,
       %XK: !xern.tensor<[<"D",  64>, <"Sk", 64>], f32>,
       %V:  !xern.tensor<[<"Sk", 64>, <"Dv", 64>], f32>,
       %R:  !xern.tensor<[<"T",  64>, <"Dv", 64>], f32>):
  %S = "xern.contract"(%Q, %XK) <{contracted_indices = ["D"]}>
      : (!xern.tensor<[<"T",  64>, <"D",  64>], f32>,
         !xern.tensor<[<"D",  64>, <"Sk", 64>], f32>)
      -> !xern.tensor<[<"T", 64>, <"Sk", 64>], f32>
  %P = "xern.reduce"(%S) <{kind = 4 : i32, over_indices = ["Sk"],
                            scale = 0.125 : f32}>
      : (!xern.tensor<[<"T", 64>, <"Sk", 64>], f32>)
      -> !xern.tensor<[<"T", 64>, <"Sk", 64>], f32>
  %Z = "xern.contract"(%P, %V) <{contracted_indices = ["Sk"]}>
      : (!xern.tensor<[<"T",  64>, <"Sk", 64>], f32>,
         !xern.tensor<[<"Sk", 64>, <"Dv", 64>], f32>)
      -> !xern.tensor<[<"T", 64>, <"Dv", 64>], f32>
  %Y = "xern.add"(%Z, %R)
      : (!xern.tensor<[<"T", 64>, <"Dv", 64>], f32>,
         !xern.tensor<[<"T", 64>, <"Dv", 64>], f32>)
      -> !xern.tensor<[<"T", 64>, <"Dv", 64>], f32>
  "xern.return"(%Y) : (!xern.tensor<[<"T", 64>, <"Dv", 64>], f32>) -> ()
}) : () -> ()
