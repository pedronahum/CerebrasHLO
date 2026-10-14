// RUN: rm -rf %t && mkdir -p %t
// RUN: cerebras-hlo-translate %s -o %t
// RUN: FileCheck %s --check-prefix=LAYOUT --input-file=%t/layout.csl
// RUN: FileCheck %s --check-prefix=PE --input-file=%t/pe.csl
// RUN: FileCheck %s --check-prefix=BWD --input-file=%t/layout.csl
// RUN: FileCheck %s --check-prefix=MANIFEST --input-file=%t/manifest.json
//
// An SPMD group (DESIGN.md §12.7): a @fused kernel with spmd_ranks = 3 runs
// on three consecutive snake positions (ranks 0..2, each with pe_id 0; a
// rank finds its number at run time from its coordinates and grp_base, so
// only its position in the chain — grp_pos — and its colors are params),
// next to an ordinary one-PE @fused kernel (pe_id 1, the fourth position). The group's chain colors alternate by rank parity; the
// last rank broadcasts back on gc2. The split input and result carry their
// block layout in the manifest, positions of every rank included.

// 4 PEs on a 2x2 grid.
// LAYOUT: const gc0: color = @get_color(8);
// LAYOUT: const gc2: color = @get_color(10);
// LAYOUT: @set_rectangle(2, 2)
// LAYOUT: @set_tile_code(0, 0, "pe.csl"
// LAYOUT-NEXT: .memcpy_params = memcpy.get_params(0),
// LAYOUT-NEXT: .grp_base = 0, .grp_size = 3, .grp_pos = 0, .ge_send = gc0, .ge_recv = gc1, .gbc = gc2,
// LAYOUT-NEXT: .pe_id = 0,
// LAYOUT: @set_tile_code(1, 0, "pe.csl"
// LAYOUT: .grp_base = 0, .grp_size = 3, .grp_pos = 1, .ge_send = gc1, .ge_recv = gc0, .gbc = gc2,
// LAYOUT-NEXT: .pe_id = 0,
// LAYOUT: @set_tile_code(1, 1, "pe.csl"
// LAYOUT: .grp_base = 0, .grp_size = 3, .grp_pos = 2,
// LAYOUT-NEXT: .pe_id = 0,
// LAYOUT: @set_tile_code(0, 1, "pe.csl"
// LAYOUT: .grp_base = 3, .grp_size = 1, .grp_pos = 3,
// LAYOUT-NEXT: .pe_id = 1,
// Rank 0 sends east on gc0; rank 1 receives it from the west and sends
// south (the snake turns) on gc1; the last rank broadcasts north on gc2.
// LAYOUT: @set_color_config(0, 0, gc0, .{ .routes = .{ .rx = .{ RAMP }, .tx = .{ EAST } } });
// LAYOUT: @set_color_config(0, 0, gc2, .{ .routes = .{ .rx = .{ EAST }, .tx = .{ RAMP } } });
// LAYOUT: @set_color_config(1, 0, gc1, .{ .routes = .{ .rx = .{ RAMP }, .tx = .{ SOUTH } } });
// LAYOUT: @set_color_config(1, 0, gc0, .{ .routes = .{ .rx = .{ WEST }, .tx = .{ RAMP } } });
// LAYOUT: @set_color_config(1, 0, gc2, .{ .routes = .{ .rx = .{ SOUTH }, .tx = .{ RAMP, WEST } } });
// LAYOUT: @set_color_config(1, 1, gc1, .{ .routes = .{ .rx = .{ NORTH }, .tx = .{ RAMP } } });
// LAYOUT: @set_color_config(1, 1, gc2, .{ .routes = .{ .rx = .{ RAMP }, .tx = .{ NORTH } } });
// The backward chain for segmented broadcasts: rank 1 sends west on gc3,
// rank 0 receives it from the east; rank 2 sends north on gc4, rank 1
// receives it from the south.
// BWD: @set_color_config(0, 0, gc3, .{ .routes = .{ .rx = .{ EAST }, .tx = .{ RAMP } } });
// BWD: @set_color_config(1, 0, gc3, .{ .routes = .{ .rx = .{ RAMP }, .tx = .{ WEST } } });
// BWD: @set_color_config(1, 0, gc4, .{ .routes = .{ .rx = .{ SOUTH }, .tx = .{ RAMP } } });
// BWD: @set_color_config(1, 1, gc4, .{ .routes = .{ .rx = .{ RAMP }, .tx = .{ NORTH } } });

// PE: param grp_base: i16;
// PE: var grp_rank: i16 = 0;
// Each consumer of in0 holds what it reads: a rank its 4-word block, the
// one-PE kernel the whole 12 words.
// PE: var in0 = @zeros([if (pe_id == 0) 4 else if (pe_id == 1) 12 else 1]f32);
// PE: fn grp_bcast(src: [*]u32, s: i16, dst: [*]u32, n: i16) void {
// PE: fn grp_send_next(src: [*]u32, n: i16) void {
// PE: fn grp_recv_prev(dst: [*]u32, n: i16) void {
// PE: fn grp_bcast_seg(src: [*]u32, s: i16, dst: [*]u32, n: i16, lo: i16, hi: i16) void {
// PE: grp_rank = p - grp_base;
// PE: if (grp_pos < 2) {
// PE-NEXT: @initialize_queue(g_oq_e, .{ .color = ge_send });

// MANIFEST: { "name": "in0", "shape": [12], "dtype": "f32", "spmd": { "ranks": {{\[\[}}0, 0], [1, 0], [1, 1]], "dims": [0], "blocks": [4], "counts": [3], "words": 1 }, "pe": [0, 0] },
// MANIFEST: { "name": "in0", "shape": [12], "dtype": "f32", "pe": [0, 1] }
// MANIFEST: { "name": "out0", "shape": [12], "dtype": "f32", "spmd": { "ranks": {{\[\[}}0, 0], [1, 0], [1, 1]], "dims": [0], "blocks": [4], "counts": [3], "words": 1 }, "pe": [0, 0] },
// MANIFEST: { "name": "out1", "shape": [12], "dtype": "f32", "pe": [0, 1] }
fabric.program dims [11, 4] {
  fabric.rect shape [1, 1] {
    %0 = fabric.dist "in0" : <f32, [4]>
    %1 = fabric.kernel @fused(%0) {csl_body = "  const xo: [*]f32 = @ptrcast([*]f32, &@@OUT@@);\0A", csl_decls = "", spmd_in = [{blocks = array<i64: 4>, counts = array<i64: 3>, dims = array<i64: 0>, shape = array<i64: 12>, words = 1 : i64}], spmd_out = {blocks = array<i64: 4>, counts = array<i64: 3>, dims = array<i64: 0>, shape = array<i64: 12>, words = 1 : i64}, spmd_ranks = 3 : i64} : (!fabric.dtensor<f32, [4]>) -> !fabric.dtensor<f32, [4]>
    fabric.collect "out0", %1 : <f32, [4]>
  }
  fabric.rect shape [1, 1] {
    %0 = fabric.dist "in0" : <f32, [12]>
    %1 = fabric.kernel @fused(%0) {csl_body = "  const xo: [*]f32 = @ptrcast([*]f32, &@@OUT@@);\0A", csl_decls = ""} : (!fabric.dtensor<f32, [12]>) -> !fabric.dtensor<f32, [12]>
    fabric.collect "out1", %1 : <f32, [12]>
  }
}
