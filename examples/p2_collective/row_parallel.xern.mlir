// A row-parallel matmul in Xern MLIR at the interception point (DESIGN.md
// §10), in generic op form. The weight W is FSDP-sharded across the `data`
// mesh axis, so XERN inserts a `xern.collective` all-gather before the
// contraction. On a single wafer the weight is whole, so SDY ingestion folds
// the collective to identity — this lowers to the same gemm as p2_matmul.
//
// Hand-written (like p2_matmul's dump) with concrete 4x4 shapes: a real FSDP
// xernc dump carries dynamic dims, which cannot lower to a concrete fabric
// program. The `xern.collective` op form mirrors a real dump exactly.
"xern.kernel"() <{sym_name = "row_parallel"}> ({
^entry(%A: !xern.tensor<[<"M", 4>, <"K", 4>], f32>,
       %W: !xern.tensor<[<"K", 4>, <"N", 4>], f32>):
  %Wg = "xern.collective"(%W) <{device_set = "cluster", kind = 1 : i32, reduce_op = ""}>
      {fsdp_all_gather = true, mesh_axis = "data"}
      : (!xern.tensor<[<"K", 4>, <"N", 4>], f32>)
      -> !xern.tensor<[<"K", 4>, <"N", 4>], f32>
  %C = "xern.contract"(%A, %Wg) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 4>, <"K", 4>], f32>,
         !xern.tensor<[<"K", 4>, <"N", 4>], f32>)
      -> !xern.tensor<[<"M", 4>, <"N", 4>], f32>
  "xern.return"(%C) : (!xern.tensor<[<"M", 4>, <"N", 4>], f32>) -> ()
}) : () -> ()
