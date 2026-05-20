// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// The P2 front door for the rank-reducing `xern.reduce` and the trailing-
// axis `xern.broadcast` (the broadcast-back-after-reduce pattern):
//   mu = mean(X, over D); mub = broadcast(mu); Y = X - mub
// X fans out to the reduce and the subtraction — a non-linear graph.

// CHECK: fabric.program dims
// CHECK-DAG: fabric.kernel @reduce({{.*}}) {reduce_kind = "mean"} : ({{.*}}) -> !fabric.dtensor<f32, [16, 1]>
// CHECK-DAG: fabric.kernel @broadcast({{.*}}) {bcast_mode = 1 : i64}
// CHECK-DAG: fabric.kernel @sub
// CHECK-DAG: fabric.collect "Y"
"xern.kernel"() ({
^entry(%X: !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>):
  %mu = "xern.reduce"(%X) {kind = 1 : i32, over_indices = ["D"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>], f32>
  %mub = "xern.broadcast"(%mu) {added_indices = ["D"]}
      : (!xern.tensor<[#xern.index<"T", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %Y = "xern.elementwise"(%X, %mub) {op_kind = "sub"}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  "xern.return"(%Y)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>) -> ()
}) {sym_name = "mean_center"} : () -> ()
