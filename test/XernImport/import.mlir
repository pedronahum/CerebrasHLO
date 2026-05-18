// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// The P2 front door: a Xern matmul lowers to fabric.kernel @gemm.

// CHECK: fabric.program
// CHECK: fabric.rect shape [1, 1]
// CHECK: fabric.dist "g0"
// CHECK: fabric.dist "g1"
// CHECK: fabric.kernel @gemm
// CHECK: fabric.collect "Y"
"xern.kernel"() ({
^entry(%A: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"K", 16>], f32>,
       %B: !xern.tensor<[#xern.index<"K", 16>, #xern.index<"N", 16>], f32>):
  %C = "xern.contract"(%A, %B) {contracted_indices = ["K"]}
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"K", 16>], f32>,
         !xern.tensor<[#xern.index<"K", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>
  "xern.return"(%C)
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>) -> ()
}) {sym_name = "matmul"} : () -> ()
