"builtin.module"() <{sym_name = "/Users/pedro/programming/XERN/examples/40_layernorm_smoke.xern"}> ({
  "xern.kernel"() <{any_layout = false, diff_order = 1 : i64, differentiable = false, function_type = (!xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"FeatureDim", -1>], f32>, !xern.tensor<[<"FeatureDim", -1>], f32>, !xern.tensor<[<"FeatureDim", -1>], f32>) -> !xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"FeatureDim", -1>], f32>, sym_name = "layer_norm_kernel"}> ({
  ^bb0(%arg0: !xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"FeatureDim", -1>], f32>, %arg1: !xern.tensor<[<"FeatureDim", -1>], f32>, %arg2: !xern.tensor<[<"FeatureDim", -1>], f32>):
    %10 = "xat.layernorm_reduce"(%arg0, %arg1, %arg2) <{epsilon = 9.99999974E-6 : f32}> : (!xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"FeatureDim", -1>], f32>, !xern.tensor<[<"FeatureDim", -1>], f32>, !xern.tensor<[<"FeatureDim", -1>], f32>) -> !xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"FeatureDim", -1>], f32>
    "xern.return"(%10) : (!xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"FeatureDim", -1>], f32>) -> ()
  }) : () -> ()
  "xern.kernel"() <{any_layout = false, diff_order = 0 : i64, differentiable = false, function_type = () -> !xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"FeatureDim", -1>], f32>, sym_name = "main"}> ({
    %0 = "xern.constant"() <{value = dense<0.000000e+00> : tensor<f32>}> : () -> !xern.tensor<[], f32>
    %1 = "xern.constant"() <{value = dense<1.000000e+00> : tensor<f32>}> : () -> !xern.tensor<[], f32>
    %2 = "xern.rng"(%0, %1) <{distribution = "normal"}> : (!xern.tensor<[], f32>, !xern.tensor<[], f32>) -> !xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"FeatureDim", -1>], f32>
    %3 = "xern.constant"() <{value = dense<0.000000e+00> : tensor<f32>}> : () -> !xern.tensor<[], f32>
    %4 = "xern.constant"() <{value = dense<1.000000e+00> : tensor<f32>}> : () -> !xern.tensor<[], f32>
    %5 = "xern.rng"(%3, %4) <{distribution = "normal"}> : (!xern.tensor<[], f32>, !xern.tensor<[], f32>) -> !xern.tensor<[<"FeatureDim", -1>], f32>
    %6 = "xern.constant"() <{value = dense<0.000000e+00> : tensor<f32>}> : () -> !xern.tensor<[], f32>
    %7 = "xern.constant"() <{value = dense<1.000000e+00> : tensor<f32>}> : () -> !xern.tensor<[], f32>
    %8 = "xern.rng"(%6, %7) <{distribution = "normal"}> : (!xern.tensor<[], f32>, !xern.tensor<[], f32>) -> !xern.tensor<[<"FeatureDim", -1>], f32>
    %9 = "xern.call"(%2, %5, %8) <{callee = @layer_norm_kernel}> : (!xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"FeatureDim", -1>], f32>, !xern.tensor<[<"FeatureDim", -1>], f32>, !xern.tensor<[<"FeatureDim", -1>], f32>) -> !xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"FeatureDim", -1>], f32>
    "xern.return"(%9) : (!xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"FeatureDim", -1>], f32>) -> ()
  }) : () -> ()
}) : () -> ()

