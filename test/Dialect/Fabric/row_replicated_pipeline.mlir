// RUN: rm -rf %t && mkdir -p %t
// RUN: cerebras-hlo-translate %s -o %t
// RUN: FileCheck %s --check-prefix=MANIFEST --input-file=%t/manifest.json
// RUN: FileCheck %s --check-prefix=LAYOUT --input-file=%t/layout.csl
//
// Row-replicated composition (DESIGN.md §17.5 step 5). A uniformly
// `shard [4,1]` linear pipeline (@gemm -> @rmsnorm) composes onto a 2x4 PE
// grid — 4 independent rows, each running the chain on 16 of the 64 rows.

// The per-PE row count is M/T = 64/4 = 16.
// MANIFEST: "cslc_params": "M:16,K:16,N:16"
// MANIFEST: "tiles": 4
// A is split across the rows; the weight B and the gamma are replicated.
// MANIFEST: "name": "A", "shape": [64, 16], "dtype": "f32", "tiling": "rows", "col": 0
// MANIFEST: "name": "B", {{.*}} "tiling": "replicated", "col": 0
// MANIFEST: "name": "G1", {{.*}} "tiling": "replicated", "col": 1
// MANIFEST: "name": "Y", "shape": [64, 16], "dtype": "f32", "tiling": "rows", "col": 1

// The chain occupies a 2-wide, 4-tall PE grid.
// LAYOUT: @set_rectangle(2, 4)
// LAYOUT: @set_tile_code(1, 3, "pe.csl"
fabric.program dims [11, 6] {
  %c = fabric.rect shape [1, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [64, 16], shard [4, 1]>
    %b = fabric.dist "B" : !fabric.dtensor<f32, [16, 16]>
    %r = fabric.kernel @gemm(%a, %b)
        : (!fabric.dtensor<f32, [64, 16], shard [4, 1]>,
           !fabric.dtensor<f32, [16, 16]>)
        -> !fabric.dtensor<f32, [64, 16], shard [4, 1]>
    fabric.yield %r : !fabric.dtensor<f32, [64, 16], shard [4, 1]>
  } -> !fabric.dtensor<f32, [64, 16], shard [4, 1]>
  fabric.rect shape [1, 1] {
    %g = fabric.dist "G" : !fabric.dtensor<f32, [16]>
    %r2 = fabric.kernel @rmsnorm(%c, %g)
        : (!fabric.dtensor<f32, [64, 16], shard [4, 1]>,
           !fabric.dtensor<f32, [16]>)
        -> !fabric.dtensor<f32, [64, 16], shard [4, 1]>
    fabric.collect "Y", %r2 : !fabric.dtensor<f32, [64, 16], shard [4, 1]>
    fabric.yield
  }
}
