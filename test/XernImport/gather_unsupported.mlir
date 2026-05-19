// RUN: cerebras-hlo-opt --xern-to-fabric --verify-diagnostics %s
//
// A `xern.gather` that is not the embedding-lookup pattern is a typed
// error — here `slice_sizes = [2, 16]` gathers a 2-row slice, not a
// single table row.

"xern.kernel"() <{sym_name = "lookup"}> ({
^entry(%table: !xern.tensor<[<"V", 32>, <"D", 16>], f32>,
       %ids:   !xern.tensor<[<"T", 16>], i32>):
  // expected-error @+1 {{unsupported xern.gather}}
  %E = "xern.gather"(%table, %ids)
      <{offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0],
        index_vector_dim = 1 : i64, slice_sizes = [2, 16]}>
      : (!xern.tensor<[<"V", 32>, <"D", 16>], f32>,
         !xern.tensor<[<"T", 16>], i32>)
      -> !xern.tensor<[<"T", 16>, <"D", 16>], f32>
  "xern.return"(%E) : (!xern.tensor<[<"T", 16>, <"D", 16>], f32>) -> ()
}) : () -> ()
