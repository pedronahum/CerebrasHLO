"builtin.module"() <{sym_name = "/Users/pedro/programming/CerebrasHLO/examples/p2_call/ffn_compose.xern"}> ({
  "xern.kernel"() <{any_layout = false, diff_order = 1 : i64, differentiable = false, function_type = (!xern.tensor<[<"B", 4>, <"D", 4>], f32>, !xern.tensor<[<"D", 4>, <"H", 8>], f32>) -> !xern.tensor<[<"B", 4>, <"H", 8>], f32>, sym_name = "proj_in"}> ({
  ^bb0(%arg5: !xern.tensor<[<"B", 4>, <"D", 4>], f32>, %arg6: !xern.tensor<[<"D", 4>, <"H", 8>], f32>):
    %8 = "xern.contract"(%arg5, %arg6) <{contracted_indices = ["D"]}> : (!xern.tensor<[<"B", 4>, <"D", 4>], f32>, !xern.tensor<[<"D", 4>, <"H", 8>], f32>) -> !xern.tensor<[<"B", 4>, <"H", 8>], f32>
    "xern.return"(%8) : (!xern.tensor<[<"B", 4>, <"H", 8>], f32>) -> ()
  }) : () -> ()
  "xern.kernel"() <{any_layout = false, diff_order = 1 : i64, differentiable = false, function_type = (!xern.tensor<[<"B", 4>, <"H", 8>], f32>, !xern.tensor<[<"H", 8>, <"D", 4>], f32>) -> !xern.tensor<[<"B", 4>, <"D", 4>], f32>, sym_name = "proj_out"}> ({
  ^bb0(%arg3: !xern.tensor<[<"B", 4>, <"H", 8>], f32>, %arg4: !xern.tensor<[<"H", 8>, <"D", 4>], f32>):
    %7 = "xern.contract"(%arg3, %arg4) <{contracted_indices = ["H"]}> : (!xern.tensor<[<"B", 4>, <"H", 8>], f32>, !xern.tensor<[<"H", 8>, <"D", 4>], f32>) -> !xern.tensor<[<"B", 4>, <"D", 4>], f32>
    "xern.return"(%7) : (!xern.tensor<[<"B", 4>, <"D", 4>], f32>) -> ()
  }) : () -> ()
  "xern.kernel"() <{any_layout = false, diff_order = 1 : i64, differentiable = false, function_type = (!xern.tensor<[<"B", 4>, <"D", 4>], f32>, !xern.tensor<[<"D", 4>, <"H", 8>], f32>, !xern.tensor<[<"H", 8>, <"D", 4>], f32>) -> !xern.tensor<[<"B", 4>, <"D", 4>], f32>, sym_name = "ffn"}> ({
  ^bb0(%arg0: !xern.tensor<[<"B", 4>, <"D", 4>], f32>, %arg1: !xern.tensor<[<"D", 4>, <"H", 8>], f32>, %arg2: !xern.tensor<[<"H", 8>, <"D", 4>], f32>):
    %4 = "xern.call"(%arg0, %arg1) <{callee = @proj_in}> : (!xern.tensor<[<"B", 4>, <"D", 4>], f32>, !xern.tensor<[<"D", 4>, <"H", 8>], f32>) -> !xern.tensor<[<"B", 4>, <"H", 8>], f32>
    %5 = "xern.unary"(%4) <{op_kind = "gelu"}> : (!xern.tensor<[<"B", 4>, <"H", 8>], f32>) -> !xern.tensor<[<"B", 4>, <"H", 8>], f32>
    %6 = "xern.call"(%5, %arg2) <{callee = @proj_out}> : (!xern.tensor<[<"B", 4>, <"H", 8>], f32>, !xern.tensor<[<"H", 8>, <"D", 4>], f32>) -> !xern.tensor<[<"B", 4>, <"D", 4>], f32>
    "xern.return"(%6) : (!xern.tensor<[<"B", 4>, <"D", 4>], f32>) -> ()
  }) : () -> ()
  "xern.kernel"() <{any_layout = false, diff_order = 0 : i64, differentiable = false, function_type = () -> !xern.tensor<[<"B", 4>, <"D", 4>], f32>, sym_name = "main"}> ({
    %0 = "xern.constant"() <{value = dense<[[1.000000e-01, 2.000000e-01, 3.000000e-01, 4.000000e-01], [5.000000e-01, 6.000000e-01, 0.699999988, 8.000000e-01], [0.899999976, 1.000000e+00, 1.100000e+00, 1.200000e+00], [1.300000e+00, 1.400000e+00, 1.500000e+00, 1.600000e+00]]> : tensor<4x4xf32>}> : () -> !xern.tensor<[<"dim_0", 4>, <"dim_1", 4>], f32>
    %1 = "xern.constant"() <{value = dense<[[1.000000e-01, 2.000000e-01, 3.000000e-01, 4.000000e-01, 5.000000e-01, 6.000000e-01, 0.699999988, 8.000000e-01], [2.000000e-01, 3.000000e-01, 4.000000e-01, 5.000000e-01, 6.000000e-01, 0.699999988, 8.000000e-01, 0.899999976], [3.000000e-01, 4.000000e-01, 5.000000e-01, 6.000000e-01, 0.699999988, 8.000000e-01, 0.899999976, 1.000000e+00], [4.000000e-01, 5.000000e-01, 6.000000e-01, 0.699999988, 8.000000e-01, 0.899999976, 1.000000e+00, 1.100000e+00]]> : tensor<4x8xf32>}> : () -> !xern.tensor<[<"dim_0", 4>, <"dim_1", 8>], f32>
    %2 = "xern.constant"() <{value = dense<[[1.000000e-01, 2.000000e-01, 3.000000e-01, 4.000000e-01], [2.000000e-01, 3.000000e-01, 4.000000e-01, 5.000000e-01], [3.000000e-01, 4.000000e-01, 5.000000e-01, 6.000000e-01], [4.000000e-01, 5.000000e-01, 6.000000e-01, 0.699999988], [5.000000e-01, 6.000000e-01, 0.699999988, 8.000000e-01], [6.000000e-01, 0.699999988, 8.000000e-01, 0.899999976], [0.699999988, 8.000000e-01, 0.899999976, 1.000000e+00], [8.000000e-01, 0.899999976, 1.000000e+00, 1.100000e+00]]> : tensor<8x4xf32>}> : () -> !xern.tensor<[<"dim_0", 8>, <"dim_1", 4>], f32>
    %3 = "xern.call"(%0, %1, %2) <{callee = @ffn}> : (!xern.tensor<[<"dim_0", 4>, <"dim_1", 4>], f32>, !xern.tensor<[<"dim_0", 4>, <"dim_1", 8>], f32>, !xern.tensor<[<"dim_0", 8>, <"dim_1", 4>], f32>) -> !xern.tensor<[<"B", 4>, <"D", 4>], f32>
    "xern.return"(%3) : (!xern.tensor<[<"B", 4>, <"D", 4>], f32>) -> ()
  }) : () -> ()
}) : () -> ()

