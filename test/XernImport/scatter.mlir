// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// The P2 front door for `xern.scatter`: a KV-cache write — whole rows of
// a rank-2 base overwritten at indexed positions — lowers to the @scatter
// kernel. `base` fans out to the scatter and the residual add, a
// non-linear graph.

// CHECK: fabric.program dims
// CHECK-DAG: fabric.dist "g1" : <f32, [8]>
// CHECK-DAG: fabric.kernel @gemm
// CHECK-DAG: fabric.kernel @scatter
// CHECK-DAG: fabric.kernel @add
// CHECK-DAG: fabric.collect "Y"
"xern.kernel"() ({
^entry(%base: !xern.tensor<[#xern.index<"V", 32>, #xern.index<"D", 16>], f32>,
       %pos:  !xern.tensor<[#xern.index<"T", 8>], i32>,
       %X:    !xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 16>], f32>,
       %W:    !xern.tensor<[#xern.index<"D", 16>, #xern.index<"E", 16>], f32>):
  %P = "xern.contract"(%X, %W) {contracted_indices = ["D"]}
      : (!xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 16>], f32>,
         !xern.tensor<[#xern.index<"D", 16>, #xern.index<"E", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 8>, #xern.index<"E", 16>], f32>
  %updated = "xern.scatter"(%base, %pos, %P)
      {update_window_dims = [1], inserted_window_dims = [0],
       scatter_dims_to_operand_dims = [0], index_vector_dim = 1 : i64}
      : (!xern.tensor<[#xern.index<"V", 32>, #xern.index<"D", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 8>], i32>,
         !xern.tensor<[#xern.index<"T", 8>, #xern.index<"E", 16>], f32>)
      -> !xern.tensor<[#xern.index<"V", 32>, #xern.index<"D", 16>], f32>
  %Y = "xern.elementwise"(%updated, %base) {op_kind = "add"}
      : (!xern.tensor<[#xern.index<"V", 32>, #xern.index<"D", 16>], f32>,
         !xern.tensor<[#xern.index<"V", 32>, #xern.index<"D", 16>], f32>)
      -> !xern.tensor<[#xern.index<"V", 32>, #xern.index<"D", 16>], f32>
  "xern.return"(%Y)
      : (!xern.tensor<[#xern.index<"V", 32>, #xern.index<"D", 16>], f32>) -> ()
}) {sym_name = "kv_scatter"} : () -> ()
