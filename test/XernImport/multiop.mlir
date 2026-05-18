// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// The P2 front door, multi-op: a 2-operation Xern program (contract then
// rmsnorm) lowers to a 2-rectangle Fabric program — one rectangle per op,
// the contract's result threaded into the rmsnorm rectangle.

// CHECK: fabric.program
// CHECK: fabric.rect shape [1, 1]
// CHECK: fabric.dist "g0"
// CHECK: fabric.dist "g1"
// CHECK: %[[C:.*]] = fabric.kernel @gemm
// CHECK: fabric.yield %[[C]]
// CHECK: fabric.rect shape [1, 1]
// CHECK: fabric.dist "g2"
// CHECK: fabric.kernel @rmsnorm
// CHECK: fabric.collect "Y"
"xern.kernel"() ({
^entry(%A: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"K", 16>], f32>,
       %B: !xern.tensor<[#xern.index<"K", 16>, #xern.index<"N", 16>], f32>,
       %G: !xern.tensor<[#xern.index<"N", 16>], f32>):
  %C = "xern.contract"(%A, %B) {contracted_indices = ["K"]}
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"K", 16>], f32>,
         !xern.tensor<[#xern.index<"K", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>
  %Y = "xern.rmsnorm"(%C, %G)
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>,
         !xern.tensor<[#xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>
  "xern.return"(%Y)
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>) -> ()
}) {sym_name = "mlp_block"} : () -> ()
