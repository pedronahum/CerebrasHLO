// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// The P2 front door, a full transformer layer: 12 Xern ops lower to a
// 12-rectangle Fabric program with @rmsnorm, @gemm, @attention, @gelu, @add.

// CHECK: fabric.program
// CHECK: fabric.kernel @rmsnorm
// CHECK: fabric.kernel @gemm
// CHECK: fabric.kernel @attention
// CHECK: fabric.kernel @gelu
// CHECK: fabric.kernel @add
// CHECK: fabric.collect "Y"
"xern.kernel"() ({
^entry(%x:  !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
       %g1: !xern.tensor<[#xern.index<"M", 16>], f32>,
       %Wq: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>,
       %Wk: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>,
       %Wv: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>,
       %Wo: !xern.tensor<[#xern.index<"D", 16>, #xern.index<"M", 16>], f32>,
       %g2: !xern.tensor<[#xern.index<"M", 16>], f32>,
       %W1: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"H", 32>], f32>,
       %W2: !xern.tensor<[#xern.index<"H", 32>, #xern.index<"M", 16>], f32>):
  %nx = "xern.rmsnorm"(%x, %g1)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
         !xern.tensor<[#xern.index<"M", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %Q = "xern.contract"(%nx, %Wq) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
         !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %K = "xern.contract"(%nx, %Wk) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
         !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %V = "xern.contract"(%nx, %Wv) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
         !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %A = "xern.attention"(%Q, %K, %V)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %O = "xern.contract"(%A, %Wo) {contracted_indices = ["D"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>,
         !xern.tensor<[#xern.index<"D", 16>, #xern.index<"M", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %a = "xern.add"(%x, %O)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %na = "xern.rmsnorm"(%a, %g2)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
         !xern.tensor<[#xern.index<"M", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %h1 = "xern.contract"(%na, %W1) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
         !xern.tensor<[#xern.index<"M", 16>, #xern.index<"H", 32>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"H", 32>], f32>
  %h2 = "xern.gelu"(%h1)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"H", 32>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"H", 32>], f32>
  %h3 = "xern.contract"(%h2, %W2) {contracted_indices = ["H"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"H", 32>], f32>,
         !xern.tensor<[#xern.index<"H", 32>, #xern.index<"M", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %y = "xern.add"(%a, %h3)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  "xern.return"(%y)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>) -> ()
}) {sym_name = "transformer_layer"} : () -> ()
