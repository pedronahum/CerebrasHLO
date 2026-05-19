// An embedding-lookup graph in Xern MLIR exercising `xern.gather`:
//   E  = gather(table, ids)   table[V,D] indexed by ids[T] -> E[T,D]
//   P1 = E @ W1               [16,16] @ [16,16]            -> [16,16]
//   P2 = E @ W2               [16,16] @ [16,16]            -> [16,16]
//   Y  = P1 + P2              elementwise add              -> [16,16]
// E fans out to the two projections — a non-linear graph, so the generic
// graph composer places each of the 4 ops on its own PE rectangle.
"xern.kernel"() ({
^entry(%table: !xern.tensor<[#xern.index<"V", 32>, #xern.index<"D", 16>], f32>,
       %ids:   !xern.tensor<[#xern.index<"T", 16>], i32>,
       %W1:    !xern.tensor<[#xern.index<"D", 16>, #xern.index<"N", 16>], f32>,
       %W2:    !xern.tensor<[#xern.index<"D", 16>, #xern.index<"N", 16>], f32>):
  %E = "xern.gather"(%table, %ids)
      {offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0],
       index_vector_dim = 1 : i64, slice_sizes = [1, 16]}
      : (!xern.tensor<[#xern.index<"V", 32>, #xern.index<"D", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>], i32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %P1 = "xern.contract"(%E, %W1) {contracted_indices = ["D"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>,
         !xern.tensor<[#xern.index<"D", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>
  %P2 = "xern.contract"(%E, %W2) {contracted_indices = ["D"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>,
         !xern.tensor<[#xern.index<"D", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>
  %Y = "xern.elementwise"(%P1, %P2) {op_kind = "add"}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>
  "xern.return"(%Y)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>) -> ()
}) {sym_name = "embedding"} : () -> ()
