// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// `xat.flash_attention` and `xat.causal_flash_attention` route to
// `@attention` — the math is identical (tile-loop predication is the
// kernel's responsibility today; causal mask is supported, sliding window
// is rejected upstream). Both branches feed into an add to keep the graph
// non-linear for the composer.

// CHECK: fabric.program dims
// CHECK-COUNT-2: fabric.kernel @attention
// CHECK-DAG: fabric.kernel @add
// CHECK-DAG: fabric.collect "Y"
"xern.kernel"() ({
^entry(%Q:  !xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>,
       %K:  !xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>,
       %V:  !xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>):
  %A = "xat.flash_attention"(%Q, %K, %V) {scale = 0.3535 : f32}
      : (!xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>,
         !xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>,
         !xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>)
      -> !xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>
  %B = "xat.causal_flash_attention"(%Q, %K, %V)
      {scale = 0.3535 : f32, mask_type = "causal"}
      : (!xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>,
         !xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>,
         !xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>)
      -> !xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>
  %Y = "xern.add"(%A, %B)
      : (!xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>,
         !xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>)
      -> !xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>
  "xern.return"(%Y)
      : (!xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>) -> ()
}) {sym_name = "flash"} : () -> ()
