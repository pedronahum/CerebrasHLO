// RUN: rm -rf %t && mkdir -p %t
// RUN: cerebras-hlo-translate %s -o %t
// RUN: FileCheck %s --check-prefix=MANIFEST --input-file=%t/manifest.json
// RUN: FileCheck %s --check-prefix=PE --input-file=%t/pe.csl
// RUN: FileCheck %s --check-prefix=LAYOUT --input-file=%t/layout.csl
//
// 2-D on-fabric relayout lowering (DESIGN.md §17.3 — 2-D spatial stages,
// slice 1). A standalone `dist -> relayout -> collect` whose relayout takes a
// `[P,P]` block-distributed tensor to the unsharded `[]` layout is emitted as
// an on-fabric gather: the P*P PEs are chained in boustrophedon (snake)
// order onto PE(0,0).

// MANIFEST: "kernel": "block_gather"
// MANIFEST: "grid": 4
// X arrives block-distributed over the tile; the result is read from PE 0.
// MANIFEST: "name": "X", "shape": [64, 64], "dtype": "f32", "tiling": "blocks"
// MANIFEST: "name": "X", "shape": [64, 64], "dtype": "f32", "pe": [0, 0]

// The gather chain is topology-agnostic — the same body as the 1-D strip.
// PE: fn send_prev() void
// PE: fn recv_next() void

// A 4x4 tile, 15 snake hop colors. Hop 0 runs east-to-west within row 0;
// the row-0/row-1 turn (hop 3) sends north.
// LAYOUT: @set_rectangle(4, 4)
// LAYOUT: @set_color_config(1, 0, c0, {{.*}}.tx = .{ WEST }
// LAYOUT: @set_color_config(3, 1, c3, {{.*}}.tx = .{ NORTH }
fabric.program dims [13, 13] {
  fabric.rect shape [4, 4] {
    %x = fabric.dist "X" : !fabric.dtensor<f32, [64, 64], shard [4, 4]>
    %y = fabric.relayout %x
       : !fabric.dtensor<f32, [64, 64], shard [4, 4]>
      -> !fabric.dtensor<f32, [64, 64]>
    fabric.collect "Y", %y : !fabric.dtensor<f32, [64, 64]>
    fabric.yield
  }
}
