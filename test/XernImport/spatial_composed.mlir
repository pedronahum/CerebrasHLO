// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// DESIGN.md §17.5 slice 2 — a `xern.contract` large enough to auto-lower
// spatially (M=K=N=64 → P=4 via `autoGemmGrid`) inside a 3-op composed graph
// emits a [4,4] gemm rect bracketed by program-level `fabric.relayout` ops:
// an `[]` → `shard [4,4]` widening on the upstream rmsnorm's result, and a
// `shard [4,4]` → `[]` narrowing before the downstream @add consumes it.
// Spatial overrides row-replication for slice 2a — the [4,4] block and the
// `shard [T,1]` strip are different layouts and bracketing both is later
// (slice 3).

// CHECK: fabric.program
// CHECK: fabric.rect shape [1, 1]
// CHECK: fabric.kernel @rmsnorm
// CHECK: fabric.relayout {{.*}} : <f32, [64, 64]> -> <f32, [64, 64], shard[4, 4]>
// CHECK: fabric.rect shape [4, 4]
// CHECK: fabric.dist "g2"{{.*}}shard[4, 4]
// CHECK: fabric.kernel @gemm
// CHECK: fabric.relayout {{.*}} : <f32, [64, 64], shard[4, 4]> -> <f32, [64, 64]>
// CHECK: fabric.rect shape [1, 1]
// CHECK: fabric.kernel @add
// CHECK: fabric.collect "Y"
"xern.kernel"() <{sym_name = "spatial_composed"}> ({
^entry(%X:     !xern.tensor<[<"M", 64>, <"K", 64>], f32>,
       %gamma: !xern.tensor<[<"K", 64>], f32>,
       %W:     !xern.tensor<[<"K", 64>, <"N", 64>], f32>,
       %B:     !xern.tensor<[<"M", 64>, <"N", 64>], f32>):
  %h = "xern.rmsnorm"(%X, %gamma)
      : (!xern.tensor<[<"M", 64>, <"K", 64>], f32>,
         !xern.tensor<[<"K", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"K", 64>], f32>
  %c = "xern.contract"(%h, %W) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 64>, <"K", 64>], f32>,
         !xern.tensor<[<"K", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %y = "xern.add"(%c, %B)
      : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>,
         !xern.tensor<[<"M", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  "xern.return"(%y) : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>) -> ()
}) : () -> ()
