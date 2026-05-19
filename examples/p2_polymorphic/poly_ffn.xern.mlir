"builtin.module"() <{sym_name = "examples/p2_polymorphic/poly_ffn.xern"}> ({
  "xern.kernel"() <{any_layout = false, diff_order = 1 : i64, differentiable = false, function_type = (!xern.tensor<[<"Batch", -1>, <"Dim", -1>], f32>, !xern.tensor<[<"Dim", -1>, <"Hidden", -1>], f32>) -> !xern.tensor<[<"Batch", -1>, <"Hidden", -1>], f32>, sym_name = "column_parallel"}> ({
  ^bb0(%arg5: !xern.tensor<[<"Batch", -1>, <"Dim", -1>], f32>, %arg6: !xern.tensor<[<"Dim", -1>, <"Hidden", -1>], f32>):
    %4 = "xern.contract"(%arg5, %arg6) <{contracted_indices = ["Dim"]}> : (!xern.tensor<[<"Batch", -1>, <"Dim", -1>], f32>, !xern.tensor<[<"Dim", -1>, <"Hidden", -1>], f32>) -> !xern.tensor<[<"Batch", -1>, <"Hidden", -1>], f32>
    "xern.return"(%4) : (!xern.tensor<[<"Batch", -1>, <"Hidden", -1>], f32>) -> ()
  }) : () -> ()
  "xern.kernel"() <{any_layout = false, diff_order = 1 : i64, differentiable = false, function_type = (!xern.tensor<[<"Batch", -1>, <"Hidden", -1>], f32>, !xern.tensor<[<"Hidden", -1>, <"Dim", -1>], f32>) -> !xern.tensor<[<"Batch", -1>, <"Dim", -1>], f32>, sym_name = "row_parallel"}> ({
  ^bb0(%arg3: !xern.tensor<[<"Batch", -1>, <"Hidden", -1>], f32>, %arg4: !xern.tensor<[<"Hidden", -1>, <"Dim", -1>], f32>):
    %3 = "xern.contract"(%arg3, %arg4) <{contracted_indices = ["Hidden"]}> : (!xern.tensor<[<"Batch", -1>, <"Hidden", -1>], f32>, !xern.tensor<[<"Hidden", -1>, <"Dim", -1>], f32>) -> !xern.tensor<[<"Batch", -1>, <"Dim", -1>], f32>
    "xern.return"(%3) : (!xern.tensor<[<"Batch", -1>, <"Dim", -1>], f32>) -> ()
  }) : () -> ()
  "xern.kernel"() <{any_layout = false, diff_order = 1 : i64, differentiable = false, function_type = (!xern.tensor<[<"Batch", -1>, <"Dim", -1>], f32>, !xern.tensor<[<"Dim", -1>, <"Hidden", -1>], f32>, !xern.tensor<[<"Hidden", -1>, <"Dim", -1>], f32>) -> !xern.tensor<[<"Batch", -1>, <"Dim", -1>], f32>, sym_name = "megatron_ffn"}> ({
  ^bb0(%arg0: !xern.tensor<[<"Batch", -1>, <"Dim", -1>], f32>, %arg1: !xern.tensor<[<"Dim", -1>, <"Hidden", -1>], f32>, %arg2: !xern.tensor<[<"Hidden", -1>, <"Dim", -1>], f32>):
    %0 = "xern.call"(%arg0, %arg1) <{callee = @column_parallel}> : (!xern.tensor<[<"Batch", -1>, <"Dim", -1>], f32>, !xern.tensor<[<"Dim", -1>, <"Hidden", -1>], f32>) -> !xern.tensor<[<"Batch", -1>, <"Hidden", -1>], f32>
    %1 = "xern.unary"(%0) <{op_kind = "gelu"}> : (!xern.tensor<[<"Batch", -1>, <"Hidden", -1>], f32>) -> !xern.tensor<[<"Batch", -1>, <"Hidden", -1>], f32>
    %2 = "xern.call"(%1, %arg2) <{callee = @row_parallel}> : (!xern.tensor<[<"Batch", -1>, <"Hidden", -1>], f32>, !xern.tensor<[<"Hidden", -1>, <"Dim", -1>], f32>) -> !xern.tensor<[<"Batch", -1>, <"Dim", -1>], f32>
    "xern.return"(%2) : (!xern.tensor<[<"Batch", -1>, <"Dim", -1>], f32>) -> ()
  }) : () -> ()
}) : () -> ()

