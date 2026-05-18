// RUN: rm -rf %t && mkdir -p %t
// RUN: cerebras-hlo-translate %s -o %t
// RUN: FileCheck %s --check-prefix=MANIFEST --input-file=%t/manifest.json
// RUN: FileCheck %s --check-prefix=LAYOUT --input-file=%t/layout.csl
//
// Row-replicated composition of a non-linear topology (DESIGN.md §17.5
// step 5). A uniformly `shard [4,1]` residual diamond — y = x + f(x) — is
// composed by the generic graph composer, which row-replicates its
// boustrophedon placement across 4 PE bands.

// MANIFEST: "tiles": 4
// MANIFEST: "band_height": 2
// MANIFEST: "name": "A", "shape": [64, 24], {{.*}} "tiling": "rows"
// MANIFEST: "name": "B", "shape": [24, 16], {{.*}} "tiling": "replicated"
// MANIFEST: "name": "Y", "shape": [64, 16], {{.*}} "tiling": "rows"

// 3 rectangles on a 2x2 grid, replicated across 4 bands -> a 2x8 PE grid.
// LAYOUT: row-replicated across 4 bands
// LAYOUT: @set_rectangle(2, 8)
fabric.program dims [11, 10] {
  %x = fabric.rect shape [1, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [64, 24], shard [4, 1]>
    %b = fabric.dist "B" : !fabric.dtensor<f32, [24, 16]>
    %r = fabric.kernel @gemm(%a, %b)
        : (!fabric.dtensor<f32, [64, 24], shard [4, 1]>,
           !fabric.dtensor<f32, [24, 16]>)
        -> !fabric.dtensor<f32, [64, 16], shard [4, 1]>
    fabric.yield %r : !fabric.dtensor<f32, [64, 16], shard [4, 1]>
  } -> !fabric.dtensor<f32, [64, 16], shard [4, 1]>
  %fx = fabric.rect shape [1, 1] {
    %g = fabric.dist "G" : !fabric.dtensor<f32, [16]>
    %r2 = fabric.kernel @rmsnorm(%x, %g)
        : (!fabric.dtensor<f32, [64, 16], shard [4, 1]>,
           !fabric.dtensor<f32, [16]>)
        -> !fabric.dtensor<f32, [64, 16], shard [4, 1]>
    fabric.yield %r2 : !fabric.dtensor<f32, [64, 16], shard [4, 1]>
  } -> !fabric.dtensor<f32, [64, 16], shard [4, 1]>
  fabric.rect shape [1, 1] {
    %y = fabric.kernel @add(%x, %fx)
        : (!fabric.dtensor<f32, [64, 16], shard [4, 1]>,
           !fabric.dtensor<f32, [64, 16], shard [4, 1]>)
        -> !fabric.dtensor<f32, [64, 16], shard [4, 1]>
    fabric.collect "Y", %y : !fabric.dtensor<f32, [64, 16], shard [4, 1]>
    fabric.yield
  }
}
