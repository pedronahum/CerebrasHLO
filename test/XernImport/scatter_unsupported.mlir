// RUN: cerebras-hlo-opt --xern-to-fabric --verify-diagnostics %s
//
// A `xern.scatter` that is not the row-scatter pattern is a typed error —
// here `inserted_window_dims = [1]` index-selects the feature dimension,
// not a whole base row.

"xern.kernel"() <{sym_name = "write"}> ({
^entry(%base: !xern.tensor<[<"V", 32>, <"D", 16>], f32>,
       %pos:  !xern.tensor<[<"T", 8>], i32>,
       %upd:  !xern.tensor<[<"T", 8>, <"D", 16>], f32>):
  // expected-error @+1 {{unsupported xern.scatter}}
  %y = "xern.scatter"(%base, %pos, %upd)
      <{update_window_dims = [1], inserted_window_dims = [1],
        scatter_dims_to_operand_dims = [0], index_vector_dim = 1 : i64}>
      : (!xern.tensor<[<"V", 32>, <"D", 16>], f32>,
         !xern.tensor<[<"T", 8>], i32>,
         !xern.tensor<[<"T", 8>, <"D", 16>], f32>)
      -> !xern.tensor<[<"V", 32>, <"D", 16>], f32>
  "xern.return"(%y) : (!xern.tensor<[<"V", 32>, <"D", 16>], f32>) -> ()
}) : () -> ()
