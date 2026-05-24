// RUN: cerebras-hlo-opt --xern-to-fabric="gemm-grid=4" %s | FileCheck %s
//
// DESIGN.md §17.5 slice 2b.3 chained — a two-gemm chain (transformer FFN
// pattern). Each gemm becomes a [P,P] spatial rect; the chain produces
// 4 rects + 3 relayouts, the middle relayout (unsharded -> shard[P,P])
// being the inter-block scatter feed for block 2's A operand. The
// emitter (`emitComposedSpatialChain` in `lib/Emit/CslEmitter.cpp`)
// matches exactly this shape.

// CHECK: fabric.program
// CHECK: fabric.rect shape [4, 4]
// CHECK: fabric.dist "g0"{{.*}}shard[4, 4]
// CHECK: fabric.dist "g1"{{.*}}shard[4, 4]
// CHECK: fabric.kernel @gemm
// CHECK: fabric.relayout {{.*}} : <f32, [16, 16], shard[4, 4]> -> <f32, [16, 16]>
// CHECK: fabric.rect shape [1, 1]
// CHECK: fabric.kernel @add
// CHECK: fabric.relayout {{.*}} : <f32, [16, 16]> -> <f32, [16, 16], shard[4, 4]>
// CHECK: fabric.rect shape [4, 4]
// CHECK: fabric.kernel @gemm
// CHECK: fabric.relayout {{.*}} : <f32, [16, 16], shard[4, 4]> -> <f32, [16, 16]>
// CHECK: fabric.rect shape [1, 1]
// CHECK: fabric.kernel @add
// CHECK: fabric.collect "Y"
"xern.kernel"() <{sym_name = "chained_gemms"}> ({
^entry(%A1: !xern.tensor<[<"M", 16>, <"K", 16>], f32>,
       %B1: !xern.tensor<[<"K", 16>, <"N", 16>], f32>,
       %D1: !xern.tensor<[<"M", 16>, <"N", 16>], f32>,
       %B2: !xern.tensor<[<"N", 16>, <"P", 16>], f32>,
       %D2: !xern.tensor<[<"M", 16>, <"P", 16>], f32>):
  %C1 = "xern.contract"(%A1, %B1) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 16>, <"K", 16>], f32>,
         !xern.tensor<[<"K", 16>, <"N", 16>], f32>)
      -> !xern.tensor<[<"M", 16>, <"N", 16>], f32>
  %Y1 = "xern.add"(%C1, %D1)
      : (!xern.tensor<[<"M", 16>, <"N", 16>], f32>,
         !xern.tensor<[<"M", 16>, <"N", 16>], f32>)
      -> !xern.tensor<[<"M", 16>, <"N", 16>], f32>
  %C2 = "xern.contract"(%Y1, %B2) <{contracted_indices = ["N"]}>
      : (!xern.tensor<[<"M", 16>, <"N", 16>], f32>,
         !xern.tensor<[<"N", 16>, <"P", 16>], f32>)
      -> !xern.tensor<[<"M", 16>, <"P", 16>], f32>
  %Y2 = "xern.add"(%C2, %D2)
      : (!xern.tensor<[<"M", 16>, <"P", 16>], f32>,
         !xern.tensor<[<"M", 16>, <"P", 16>], f32>)
      -> !xern.tensor<[<"M", 16>, <"P", 16>], f32>
  "xern.return"(%Y2) : (!xern.tensor<[<"M", 16>, <"P", 16>], f32>) -> ()
}) : () -> ()
