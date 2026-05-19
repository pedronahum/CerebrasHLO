// A KV-cache-write graph in Xern MLIR exercising `xern.scatter`:
//   P       = X @ W                   [8,16] @ [16,16]      -> [8,16]
//   updated = scatter(base, pos, P)   write P's rows into base[pos]
//   Y       = updated + base          elementwise add        -> [32,16]
// `base` fans out to the scatter and the residual add — a non-linear
// graph, so the generic graph composer places each of the 3 ops on its
// own PE rectangle. The scatter is the mirror of the embedding gather:
// whole rows of `base` overwritten at the indexed positions.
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
