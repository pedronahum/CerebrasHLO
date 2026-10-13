// RUN: rm -rf %t && mkdir -p %t
// RUN: cerebras-hlo-translate %s -o %t
// RUN: FileCheck %s --check-prefix=PE --input-file=%t/pe.csl
// RUN: FileCheck %s --check-prefix=MANIFEST --input-file=%t/manifest.json
//
// A @fused kernel with two results (an SPMD group computing two results of
// one cone, DESIGN.md §12.7): result 0 leaves through Cout as usual, result
// 1 through the module-scope array csl_outs names (@@PE@@ resolved), with
// its own split (spmd_outs). Every PE exports each output name; the host
// reads each from the PEs the manifest lists.

// PE: var xout0_1 = @zeros([if (pe_id == 0) 2 else 1]f32);
// PE: var xout0_1_ptr: [*]f32 = &xout0_1;
// PE: @export_symbol(Cout_ptr, "out0");
// PE-NEXT: @export_symbol(xout0_1_ptr, "out1");

// MANIFEST: { "name": "out0", "shape": [12], "dtype": "f32", "spmd": { "ranks": {{\[\[}}0, 0], [1, 0], [1, 1]], "dims": [0], "blocks": [4], "counts": [3], "words": 1 }, "pe": [0, 0] },
// MANIFEST: { "name": "out1", "shape": [6], "dtype": "f32", "spmd": { "ranks": {{\[\[}}0, 0], [1, 0], [1, 1]], "dims": [0], "blocks": [2], "counts": [3], "words": 1 }, "pe": [0, 0] }
fabric.program dims [11, 4] {
  fabric.rect shape [1, 1] {
    %0 = fabric.dist "in0" : <f32, [4]>
    %1:2 = fabric.kernel @fused(%0) {csl_body = "  const xo: [*]f32 = @ptrcast([*]f32, &@@OUT@@);\0A", csl_decls = "var xout@@PE@@_1 = @zeros([if (pe_id == @@PE@@) 2 else 1]f32);\0A", csl_outs = ["xout@@PE@@_1"], spmd_in = [{blocks = array<i64: 4>, counts = array<i64: 3>, dims = array<i64: 0>, shape = array<i64: 12>, words = 1 : i64}], spmd_out = {blocks = array<i64: 4>, counts = array<i64: 3>, dims = array<i64: 0>, shape = array<i64: 12>, words = 1 : i64}, spmd_outs = [{blocks = array<i64: 2>, counts = array<i64: 3>, dims = array<i64: 0>, shape = array<i64: 6>, words = 1 : i64}], spmd_ranks = 3 : i64} : (!fabric.dtensor<f32, [4]>) -> (!fabric.dtensor<f32, [4]>, !fabric.dtensor<f32, [2]>)
    fabric.collect "out0", %1#0 : <f32, [4]>
    fabric.collect "out1", %1#1 : <f32, [2]>
  }
}
