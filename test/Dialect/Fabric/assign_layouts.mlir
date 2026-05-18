// RUN: cerebras-hlo-opt --split-input-file --fabric-assign-layouts %s \
// RUN:   | FileCheck %s
//
// The layout-assignment pass (DESIGN.md §17.3, §17.5 step 4). A kernel on a
// `[T,1]` PE strip has its M output rows split T ways: every dtensor with M
// leading rows gains a `shard [T,1]` layout, weights stay unsharded.

// A [4,1]-strip gemm: A[64,16] and C[64,16] are row-sharded 4 ways, the
// weight B[16,16] stays unsharded.
// CHECK-LABEL: fabric.program
// CHECK: fabric.dist "A" : <f32, [64, 16], shard[4, 1]>
// CHECK: fabric.dist "B" : <f32, [16, 16]>
// CHECK: fabric.kernel @gemm({{.*}}) -> !fabric.dtensor<f32, [64, 16], shard[4, 1]>
fabric.program dims [13, 3] {
  fabric.rect shape [4, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [64, 16]>
    %b = fabric.dist "B" : !fabric.dtensor<f32, [16, 16]>
    %c = fabric.kernel @gemm(%a, %b)
        : (!fabric.dtensor<f32, [64, 16]>, !fabric.dtensor<f32, [16, 16]>)
        -> !fabric.dtensor<f32, [64, 16]>
    fabric.collect "C", %c : !fabric.dtensor<f32, [64, 16]>
    fabric.yield
  }
}

// -----

// A single-PE [1,1] rectangle implies no sharding — the pass is a no-op.
// CHECK-LABEL: fabric.program
// CHECK-NOT: shard
fabric.program dims [8, 3] {
  fabric.rect shape [1, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [16, 16]>
    %b = fabric.dist "B" : !fabric.dtensor<f32, [16, 16]>
    %c = fabric.kernel @gemm(%a, %b)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16, 16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.collect "C", %c : !fabric.dtensor<f32, [16, 16]>
    fabric.yield
  }
}
