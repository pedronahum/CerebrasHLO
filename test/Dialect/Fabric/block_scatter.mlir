// RUN: rm -rf %t && mkdir -p %t
// RUN: cerebras-hlo-translate %s -o %t
// RUN: FileCheck %s --check-prefix=MANIFEST --input-file=%t/manifest.json
// RUN: FileCheck %s --check-prefix=PE --input-file=%t/pe.csl
// RUN: FileCheck %s --check-prefix=LAYOUT --input-file=%t/layout.csl
//
// 2-D on-fabric relayout scatter (DESIGN.md §17.3 — 2-D spatial stages,
// slice 1b). A standalone `dist -> relayout -> collect` whose relayout takes
// an unsharded tensor to a `[P,P]` block layout is emitted as an on-fabric
// scatter: PE(0,0) streams the blocks along the boustrophedon (snake) chain,
// each PE keeping its own block and forwarding the rest — the mirror of the
// block gather.

// MANIFEST: "kernel": "block_scatter"
// MANIFEST: "grid": 4
// X is resident on PE 0; the result is block-distributed over the tile.
// MANIFEST: "name": "X", "shape": [64, 64], "dtype": "f32", "pe": [0, 0]
// MANIFEST: "name": "X", "shape": [64, 64], "dtype": "f32", "tiling": "blocks"

// PE: fn send_next() void
// PE: fn recv_prev() void

// A 4x4 tile, 15 snake hop colors; the stream flows forward along the snake.
// LAYOUT: @set_rectangle(4, 4)
// LAYOUT: @set_color_config(0, 0, c0, {{.*}}.tx = .{ EAST }
// LAYOUT: @set_color_config(3, 0, c3, {{.*}}.tx = .{ SOUTH }
fabric.program dims [13, 13] {
  fabric.rect shape [4, 4] {
    %x = fabric.dist "X" : !fabric.dtensor<f32, [64, 64]>
    %y = fabric.relayout %x
       : !fabric.dtensor<f32, [64, 64]>
      -> !fabric.dtensor<f32, [64, 64], shard [4, 4]>
    fabric.collect "Y", %y : !fabric.dtensor<f32, [64, 64], shard [4, 4]>
    fabric.yield
  }
}
