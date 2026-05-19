"builtin.module"() <{sym_name = "/Users/pedro/programming/CerebrasHLO/examples/p2_sharded/sharded_matmul.xern"}> ({
  "sdy.mesh"() <{mesh = #sdy.mesh<["data"=2, "model"=4]>, sym_name = "cluster"}> : () -> ()
  "xern.kernel"() <{any_layout = false, arg_shardings = [{kind = "none"}, {device_set = "cluster", kind = "shard", mesh_dim = "model", over_index = "N"}], diff_order = 1 : i64, differentiable = false, function_type = (!xern.tensor<[<"M", 4>, <"K", 4>], f32>, !xern.tensor<[<"K", 4>, <"N", 4>], f32>) -> !xern.tensor<[<"M", 4>, <"N", 4>], f32>, sym_name = "sharded_matmul"}> ({
  ^bb0(%arg0: !xern.tensor<[<"M", 4>, <"K", 4>], f32>, %arg1: !xern.tensor<[<"K", 4>, <"N", 4>], f32>):
    %3 = "xern.contract"(%arg0, %arg1) <{contracted_indices = ["K"]}> : (!xern.tensor<[<"M", 4>, <"K", 4>], f32>, !xern.tensor<[<"K", 4>, <"N", 4>], f32>) -> !xern.tensor<[<"M", 4>, <"N", 4>], f32>
    "xern.return"(%3) : (!xern.tensor<[<"M", 4>, <"N", 4>], f32>) -> ()
  }) {sdy.arg_shardings = [#sdy.sharding<@cluster, [{?}, {?}]>, #sdy.sharding<@cluster, [{?}, {"model", ?}]>], sdy.result_shardings = [#sdy.sharding<@cluster, [{?}, {?}]>]} : () -> ()
  "xern.kernel"() <{any_layout = false, diff_order = 0 : i64, differentiable = false, function_type = () -> !xern.tensor<[<"M", 4>, <"N", 4>], f32>, sym_name = "main"}> ({
    %0 = "xern.constant"() <{value = dense<[[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00], [5.000000e+00, 6.000000e+00, 7.000000e+00, 8.000000e+00], [9.000000e+00, 1.000000e+01, 1.100000e+01, 1.200000e+01], [1.300000e+01, 1.400000e+01, 1.500000e+01, 1.600000e+01]]> : tensor<4x4xf32>}> : () -> !xern.tensor<[<"dim_0", 4>, <"dim_1", 4>], f32>
    %1 = "xern.constant"() <{value = dense<[[1.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00], [0.000000e+00, 1.000000e+00, 0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00, 1.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00, 0.000000e+00, 1.000000e+00]]> : tensor<4x4xf32>}> : () -> !xern.tensor<[<"dim_0", 4>, <"dim_1", 4>], f32>
    %2 = "xern.call"(%0, %1) <{callee = @sharded_matmul}> : (!xern.tensor<[<"dim_0", 4>, <"dim_1", 4>], f32>, !xern.tensor<[<"dim_0", 4>, <"dim_1", 4>], f32>) -> !xern.tensor<[<"M", 4>, <"N", 4>], f32>
    "xern.return"(%2) : (!xern.tensor<[<"M", 4>, <"N", 4>], f32>) -> ()
  }) : () -> ()
}) {xern.device_counts = {cluster = 8 : i64}, xern.interconnect.cluster = {data = "", model = ""}} : () -> ()

