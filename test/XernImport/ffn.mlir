// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// The P2 front door, an FFN block: y = gelu(x @ W1) @ W2 lowers to a
// 3-rectangle Fabric program — the unary @gelu kernel between two @gemm.

// CHECK: fabric.program
// CHECK: fabric.kernel @gemm
// CHECK: fabric.kernel @gelu
// CHECK: fabric.kernel @gemm
// CHECK: fabric.collect "Y"
"xern.kernel"() ({
^entry(%X:  !xern.tensor<[#xern.index<"M", 16>, #xern.index<"K", 16>], f32>,
       %W1: !xern.tensor<[#xern.index<"K", 16>, #xern.index<"H", 32>], f32>,
       %W2: !xern.tensor<[#xern.index<"H", 32>, #xern.index<"N", 16>], f32>):
  %H1 = "xern.contract"(%X, %W1) {contracted_indices = ["K"]}
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"K", 16>], f32>,
         !xern.tensor<[#xern.index<"K", 16>, #xern.index<"H", 32>], f32>)
      -> !xern.tensor<[#xern.index<"M", 16>, #xern.index<"H", 32>], f32>
  %H2 = "xern.gelu"(%H1)
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"H", 32>], f32>)
      -> !xern.tensor<[#xern.index<"M", 16>, #xern.index<"H", 32>], f32>
  %Y = "xern.contract"(%H2, %W2) {contracted_indices = ["H"]}
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"H", 32>], f32>,
         !xern.tensor<[#xern.index<"H", 32>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>
  "xern.return"(%Y)
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>) -> ()
}) {sym_name = "ffn_block"} : () -> ()
