// RUN: rm -rf %t && mkdir -p %t
// RUN: cerebras-hlo-translate %s -o %t
// RUN: FileCheck %s --check-prefix=MANIFEST --input-file=%t/manifest.json
// RUN: FileCheck %s --check-prefix=PE --input-file=%t/pe.csl
// RUN: FileCheck %s --check-prefix=LAYOUT --input-file=%t/layout.csl
//
// On-fabric relayout lowering (DESIGN.md §17.5 step 5). A standalone
// `dist -> relayout -> collect` program whose relayout takes a `[4,1]`
// row-sharded tensor to the unsharded `[]` layout is emitted as an
// on-fabric gather along a 1x4 PE strip.

// MANIFEST: "kernel": "relayout_gather"
// MANIFEST: "tiles": 4
// X arrives row-tiled across the strip; the result is read back from PE 0.
// MANIFEST: "name": "X", "shape": [64, 16], "dtype": "f32", "tiling": "rows"
// MANIFEST: "name": "X", "shape": [64, 16], "dtype": "f32", "pe": [0, 0]

// Each PE appends the eastern slabs after its own and forwards the lot west.
// PE: fn send_west() void
// PE: fn recv_east() void

// 4 PEs on a 1x4 strip, 3 westward hop colors.
// LAYOUT: @set_rectangle(4, 1)
// LAYOUT: @set_color_config(1, 0, c0, {{.*}}.tx = .{ WEST }
fabric.program dims [13, 3] {
  fabric.rect shape [4, 1] {
    %x = fabric.dist "X" : !fabric.dtensor<f32, [64, 16], shard [4, 1]>
    %y = fabric.relayout %x
       : !fabric.dtensor<f32, [64, 16], shard [4, 1]>
      -> !fabric.dtensor<f32, [64, 16]>
    fabric.collect "Y", %y : !fabric.dtensor<f32, [64, 16]>
    fabric.yield
  }
}
