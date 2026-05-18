// RUN: rm -rf %t && mkdir -p %t
// RUN: not cerebras-hlo-translate %s -o %t 2>&1 | FileCheck %s
//
// The composer places each stage on one PE (DESIGN.md §17.5 step 5). A
// composed stage whose dtensors carry a non-trivial shard layout would need
// a PE tile; until multi-PE-tile composed stages are emitted, such a program
// is a typed, source-mapped error — never a silent under-tiled compile.

// CHECK: composer: a sharded stage layout needs a 4-PE tile
// CHECK-SAME: §17.5 step 5
fabric.program dims [16, 4] {
  %g = fabric.rect shape [1, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [16, 16]>
    %b = fabric.dist "B" : !fabric.dtensor<f32, [16, 16]>
    %c = fabric.kernel @gemm(%a, %b)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16, 16]>)
        -> !fabric.dtensor<f32, [16, 16], shard [4, 1]>
    fabric.yield %c : !fabric.dtensor<f32, [16, 16], shard [4, 1]>
  } -> !fabric.dtensor<f32, [16, 16], shard [4, 1]>
  fabric.rect shape [1, 1] {
    %gm = fabric.dist "G" : !fabric.dtensor<f32, [16]>
    %y = fabric.kernel @rmsnorm(%g, %gm)
        : (!fabric.dtensor<f32, [16, 16], shard [4, 1]>,
           !fabric.dtensor<f32, [16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.collect "Y", %y : !fabric.dtensor<f32, [16, 16]>
    fabric.yield
  }
}
