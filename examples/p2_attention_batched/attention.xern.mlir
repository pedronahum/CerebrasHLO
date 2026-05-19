"builtin.module"() <{sym_name = "/Users/pedro/programming/XERN/examples/44_attention_smoke.xern"}> ({
  "xern.kernel"() <{any_layout = false, diff_order = 1 : i64, differentiable = false, function_type = (!xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"HeadDim", -1>], f32>, !xern.tensor<[<"BatchHeads", -1>, <"KeySeq", -1>, <"HeadDim", -1>], f32>, !xern.tensor<[<"BatchHeads", -1>, <"KeySeq", -1>, <"HeadDim", -1>], f32>) -> !xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"HeadDim", -1>], f32>, sym_name = "attention_kernel"}> ({
  ^bb0(%arg0: !xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"HeadDim", -1>], f32>, %arg1: !xern.tensor<[<"BatchHeads", -1>, <"KeySeq", -1>, <"HeadDim", -1>], f32>, %arg2: !xern.tensor<[<"BatchHeads", -1>, <"KeySeq", -1>, <"HeadDim", -1>], f32>):
    %10 = "xat.quantize"(%arg1) <{target_dtype = "bf16"}> : (!xern.tensor<[<"BatchHeads", -1>, <"KeySeq", -1>, <"HeadDim", -1>], f32>) -> !xern.tensor<[<"BatchHeads", -1>, <"KeySeq", -1>, <"HeadDim", -1>], f32>
    %11 = "xat.qk_contract"(%arg0, %10) <{head_broadcast_factor = 1 : i64, scale = 1.000000e+00 : f32}> {xat.contracted_indices = ["HeadDim"], xat.kv_quantized = "bf16"} : (!xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"HeadDim", -1>], f32>, !xern.tensor<[<"BatchHeads", -1>, <"KeySeq", -1>, <"HeadDim", -1>], f32>) -> !xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"KeySeq", -1>], f32>
    %12 = "xat.softmax_reduce"(%11) <{axis = -1 : i64}> {xat.over_indices = ["KeySeq"]} : (!xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"KeySeq", -1>], f32>) -> !xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"KeySeq", -1>], f32>
    %13 = "xat.quantize"(%arg2) <{target_dtype = "bf16"}> : (!xern.tensor<[<"BatchHeads", -1>, <"KeySeq", -1>, <"HeadDim", -1>], f32>) -> !xern.tensor<[<"BatchHeads", -1>, <"KeySeq", -1>, <"HeadDim", -1>], f32>
    %14 = "xat.sv_contract"(%12, %13) <{head_broadcast_factor = 1 : i64}> {xat.contracted_indices = ["KeySeq"], xat.kv_quantized = "bf16"} : (!xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"KeySeq", -1>], f32>, !xern.tensor<[<"BatchHeads", -1>, <"KeySeq", -1>, <"HeadDim", -1>], f32>) -> !xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"HeadDim", -1>], f32>
    "xern.return"(%14) : (!xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"HeadDim", -1>], f32>) -> ()
  }) : () -> ()
  "xern.kernel"() <{any_layout = false, diff_order = 0 : i64, differentiable = false, function_type = () -> !xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"HeadDim", -1>], f32>, sym_name = "main"}> ({
    %0 = "xern.constant"() <{value = dense<0.000000e+00> : tensor<f32>}> : () -> !xern.tensor<[], f32>
    %1 = "xern.constant"() <{value = dense<1.000000e+00> : tensor<f32>}> : () -> !xern.tensor<[], f32>
    %2 = "xern.rng"(%0, %1) <{distribution = "normal"}> : (!xern.tensor<[], f32>, !xern.tensor<[], f32>) -> !xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"HeadDim", -1>], f32>
    %3 = "xern.constant"() <{value = dense<0.000000e+00> : tensor<f32>}> : () -> !xern.tensor<[], f32>
    %4 = "xern.constant"() <{value = dense<1.000000e+00> : tensor<f32>}> : () -> !xern.tensor<[], f32>
    %5 = "xern.rng"(%3, %4) <{distribution = "normal"}> : (!xern.tensor<[], f32>, !xern.tensor<[], f32>) -> !xern.tensor<[<"BatchHeads", -1>, <"KeySeq", -1>, <"HeadDim", -1>], f32>
    %6 = "xern.constant"() <{value = dense<0.000000e+00> : tensor<f32>}> : () -> !xern.tensor<[], f32>
    %7 = "xern.constant"() <{value = dense<1.000000e+00> : tensor<f32>}> : () -> !xern.tensor<[], f32>
    %8 = "xern.rng"(%6, %7) <{distribution = "normal"}> : (!xern.tensor<[], f32>, !xern.tensor<[], f32>) -> !xern.tensor<[<"BatchHeads", -1>, <"KeySeq", -1>, <"HeadDim", -1>], f32>
    %9 = "xern.call"(%2, %5, %8) <{callee = @attention_kernel}> : (!xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"HeadDim", -1>], f32>, !xern.tensor<[<"BatchHeads", -1>, <"KeySeq", -1>, <"HeadDim", -1>], f32>, !xern.tensor<[<"BatchHeads", -1>, <"KeySeq", -1>, <"HeadDim", -1>], f32>) -> !xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"HeadDim", -1>], f32>
    "xern.return"(%9) : (!xern.tensor<[<"BatchHeads", -1>, <"Seq", -1>, <"HeadDim", -1>], f32>) -> ()
  }) : () -> ()
}) : () -> ()

