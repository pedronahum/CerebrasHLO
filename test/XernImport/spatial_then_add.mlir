// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// DESIGN.md §17.5 slice 2b — the minimum composed program where a spatial
// gemm feeds a [1,1] downstream consumer on-fabric. The gemm's A/B come
// from host dists (no upstream relayout); only the output is bracketed by
// a `shard [P,P]` -> `[]` relayout, which the composer lowers to an on-
// fabric block-gather at SUMMA exit + a route to the add cell.

// CHECK: fabric.program
// CHECK: fabric.rect shape [4, 4]
// CHECK: fabric.dist "g0"{{.*}}shard[4, 4]
// CHECK: fabric.dist "g1"{{.*}}shard[4, 4]
// CHECK: fabric.kernel @gemm
// CHECK: fabric.relayout {{.*}} : <f32, [64, 64], shard[4, 4]> -> <f32, [64, 64]>
// CHECK: fabric.rect shape [1, 1]
// CHECK: fabric.kernel @add
// CHECK: fabric.collect "Y"
"xern.kernel"() <{sym_name = "spatial_then_add"}> ({
^entry(%A: !xern.tensor<[<"M", 64>, <"K", 64>], f32>,
       %B: !xern.tensor<[<"K", 64>, <"N", 64>], f32>,
       %D: !xern.tensor<[<"M", 64>, <"N", 64>], f32>):
  %C = "xern.contract"(%A, %B) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 64>, <"K", 64>], f32>,
         !xern.tensor<[<"K", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y = "xern.add"(%C, %D)
      : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>,
         !xern.tensor<[<"M", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  "xern.return"(%Y) : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>) -> ()
}) : () -> ()
