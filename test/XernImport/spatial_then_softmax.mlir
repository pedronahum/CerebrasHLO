// RUN: cerebras-hlo-opt --xern-to-fabric="gemm-grid=4" %s | FileCheck %s
//
// DESIGN.md §17.5 slice 3 — a gemm + row-wise softmax. Each PE in the
// PxP block keeps its cliff-sharded SUMMA output and runs softmax in
// place via a two-phase mpi_x.broadcast reduction (max, then sum-of-
// exp). Emitter pattern: 2 rects + 1 relayout, terminal [1,1] @softmax
// with 0 host dists.
//
// CHECK: fabric.program
// CHECK: fabric.rect shape [4, 4]
// CHECK: fabric.kernel @gemm
// CHECK: fabric.relayout {{.*}} : <f32, [16, 16], shard[4, 4]> -> <f32, [16, 16]>
// CHECK: fabric.rect shape [1, 1]
// CHECK: fabric.kernel @softmax
// CHECK: fabric.collect "Y"
"xern.kernel"() <{sym_name = "spatial_then_softmax"}> ({
^entry(%A: !xern.tensor<[<"M", 16>, <"K", 16>], f32>,
       %B: !xern.tensor<[<"K", 16>, <"N", 16>], f32>):
  %S = "xern.contract"(%A, %B) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 16>, <"K", 16>], f32>,
         !xern.tensor<[<"K", 16>, <"N", 16>], f32>)
      -> !xern.tensor<[<"M", 16>, <"N", 16>], f32>
  %Y = "xern.reduce"(%S) <{kind = 4 : i32, over_indices = ["N"]}>
      : (!xern.tensor<[<"M", 16>, <"N", 16>], f32>)
      -> !xern.tensor<[<"M", 16>, <"N", 16>], f32>
  "xern.return"(%Y) : (!xern.tensor<[<"M", 16>, <"N", 16>], f32>) -> ()
}) : () -> ()
