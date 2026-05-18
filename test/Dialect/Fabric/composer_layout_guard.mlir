// RUN: rm -rf %t && mkdir -p %t
// RUN: not cerebras-hlo-translate %s -o %t 2>&1 | FileCheck %s
//
// The row-replicated composer (DESIGN.md §17.5 step 5) handles a uniform
// `shard [T,1]` row sharding. A trailing-dimension shard — `shard [1,T]` —
// is not something it can place; such a program is a typed, source-mapped
// error, never a silent miscompile.

// CHECK: composer: dtensor sharding the row-replicated composer cannot handle
fabric.program dims [16, 4] {
  %g = fabric.rect shape [1, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [16, 16]>
    %b = fabric.dist "B" : !fabric.dtensor<f32, [16, 16]>
    %c = fabric.kernel @gemm(%a, %b)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16, 16]>)
        -> !fabric.dtensor<f32, [16, 16], shard [1, 4]>
    fabric.yield %c : !fabric.dtensor<f32, [16, 16], shard [1, 4]>
  } -> !fabric.dtensor<f32, [16, 16], shard [1, 4]>
  fabric.rect shape [1, 1] {
    %gm = fabric.dist "G" : !fabric.dtensor<f32, [16]>
    %y = fabric.kernel @rmsnorm(%g, %gm)
        : (!fabric.dtensor<f32, [16, 16], shard [1, 4]>,
           !fabric.dtensor<f32, [16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.collect "Y", %y : !fabric.dtensor<f32, [16, 16]>
    fabric.yield
  }
}
