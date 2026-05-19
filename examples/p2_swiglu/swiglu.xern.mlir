"builtin.module"() <{sym_name = "/Users/pedro/programming/XERN/examples/43_fused_swiglu_smoke.xern"}> ({
  "xern.kernel"() <{any_layout = false, diff_order = 1 : i64, differentiable = false, function_type = (!xern.tensor<[<"B", -1>, <"H", -1>], f32>, !xern.tensor<[<"H", -1>, <"I", -1>], f32>, !xern.tensor<[<"H", -1>, <"I", -1>], f32>, !xern.tensor<[<"I", -1>, <"H_out", -1>], f32>) -> !xern.tensor<[<"B", -1>, <"H_out", -1>], f32>, sym_name = "swiglu_kernel"}> ({
  ^bb0(%arg0: !xern.tensor<[<"B", -1>, <"H", -1>], f32>, %arg1: !xern.tensor<[<"H", -1>, <"I", -1>], f32>, %arg2: !xern.tensor<[<"H", -1>, <"I", -1>], f32>, %arg3: !xern.tensor<[<"I", -1>, <"H_out", -1>], f32>):
    %13 = "xat.fused_swiglu"(%arg0, %arg1, %arg2, %arg3) : (!xern.tensor<[<"B", -1>, <"H", -1>], f32>, !xern.tensor<[<"H", -1>, <"I", -1>], f32>, !xern.tensor<[<"H", -1>, <"I", -1>], f32>, !xern.tensor<[<"I", -1>, <"H_out", -1>], f32>) -> !xern.tensor<[<"B", -1>, <"H_out", -1>], f32>
    "xern.return"(%13) : (!xern.tensor<[<"B", -1>, <"H_out", -1>], f32>) -> ()
  }) : () -> ()
  "xern.kernel"() <{any_layout = false, diff_order = 0 : i64, differentiable = false, function_type = () -> !xern.tensor<[<"B", -1>, <"H_out", -1>], f32>, sym_name = "main"}> ({
    %0 = "xern.constant"() <{value = dense<0.000000e+00> : tensor<f32>}> : () -> !xern.tensor<[], f32>
    %1 = "xern.constant"() <{value = dense<1.000000e+00> : tensor<f32>}> : () -> !xern.tensor<[], f32>
    %2 = "xern.rng"(%0, %1) <{distribution = "normal"}> : (!xern.tensor<[], f32>, !xern.tensor<[], f32>) -> !xern.tensor<[<"B", -1>, <"H", -1>], f32>
    %3 = "xern.constant"() <{value = dense<0.000000e+00> : tensor<f32>}> : () -> !xern.tensor<[], f32>
    %4 = "xern.constant"() <{value = dense<1.000000e+00> : tensor<f32>}> : () -> !xern.tensor<[], f32>
    %5 = "xern.rng"(%3, %4) <{distribution = "normal"}> : (!xern.tensor<[], f32>, !xern.tensor<[], f32>) -> !xern.tensor<[<"H", -1>, <"I", -1>], f32>
    %6 = "xern.constant"() <{value = dense<0.000000e+00> : tensor<f32>}> : () -> !xern.tensor<[], f32>
    %7 = "xern.constant"() <{value = dense<1.000000e+00> : tensor<f32>}> : () -> !xern.tensor<[], f32>
    %8 = "xern.rng"(%6, %7) <{distribution = "normal"}> : (!xern.tensor<[], f32>, !xern.tensor<[], f32>) -> !xern.tensor<[<"H", -1>, <"I", -1>], f32>
    %9 = "xern.constant"() <{value = dense<0.000000e+00> : tensor<f32>}> : () -> !xern.tensor<[], f32>
    %10 = "xern.constant"() <{value = dense<1.000000e+00> : tensor<f32>}> : () -> !xern.tensor<[], f32>
    %11 = "xern.rng"(%9, %10) <{distribution = "normal"}> : (!xern.tensor<[], f32>, !xern.tensor<[], f32>) -> !xern.tensor<[<"I", -1>, <"H_out", -1>], f32>
    %12 = "xern.call"(%2, %5, %8, %11) <{callee = @swiglu_kernel}> : (!xern.tensor<[<"B", -1>, <"H", -1>], f32>, !xern.tensor<[<"H", -1>, <"I", -1>], f32>, !xern.tensor<[<"H", -1>, <"I", -1>], f32>, !xern.tensor<[<"I", -1>, <"H_out", -1>], f32>) -> !xern.tensor<[<"B", -1>, <"H_out", -1>], f32>
    "xern.return"(%12) : (!xern.tensor<[<"B", -1>, <"H_out", -1>], f32>) -> ()
  }) : () -> ()
}) : () -> ()

