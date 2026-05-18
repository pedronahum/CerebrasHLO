// RUN: rm -rf %t && mkdir -p %t
// RUN: cerebras-hlo-translate %s -o %t
// RUN: FileCheck %s --check-prefix=MANIFEST --input-file=%t/manifest.json
// RUN: FileCheck %s --check-prefix=PE --input-file=%t/pe.csl
//
// Layout-driven row tiling (DESIGN.md §17.1, §17.5 step 3). The kernel's
// output dtensor carries a `shard [4,1]` layout — a 4-way row shard — so the
// emitter selects the row-tiled path from the *layout*, not the rect shape.
// The 64 rows of A and C split across the [4,1] PE strip, 16 rows per PE.

// MANIFEST: "tiles": 4
// MANIFEST: "name": "A", "shape": [64, 16], "dtype": "f32", "tiling": "rows"
// PE: CerebrasHLO row-tiled gemm
// PE: fn compute() void
fabric.program dims [13, 3] {
  fabric.rect shape [4, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [64, 16], shard [4, 1]>
    %b = fabric.dist "B" : !fabric.dtensor<f32, [16, 16]>
    %c = fabric.kernel @gemm(%a, %b)
        : (!fabric.dtensor<f32, [64, 16], shard [4, 1]>,
           !fabric.dtensor<f32, [16, 16]>)
        -> !fabric.dtensor<f32, [64, 16], shard [4, 1]>
    fabric.collect "C", %c : !fabric.dtensor<f32, [64, 16], shard [4, 1]>
    fabric.yield
  }
}
