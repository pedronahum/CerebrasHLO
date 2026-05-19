// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// The P2 front door for `xern.reduce` and `xern.elementwise`: a softmax
// reduce and the four binary elementwise ops (add/sub/mul/div) lower to
// @softmax / @add / @sub / @mul / @div graph-composer kernels. S fans out
// to the softmax and the residual add — a non-linear graph.

// CHECK: fabric.program dims
// CHECK-DAG: fabric.kernel @gemm
// CHECK-DAG: fabric.kernel @softmax
// CHECK-DAG: fabric.kernel @div
// CHECK-DAG: fabric.kernel @sub
// CHECK-DAG: fabric.kernel @mul
// CHECK-DAG: fabric.kernel @add
// CHECK-DAG: fabric.collect "Y"
"xern.kernel"() ({
^entry(%X:    !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
       %W:    !xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>,
       %gate: !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>):
  %S = "xern.contract"(%X, %W) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
         !xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>
  %P = "xern.reduce"(%S) {kind = 4 : i32, over_indices = ["N"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>
  %Q = "xern.elementwise"(%P, %gate) {op_kind = "div"}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>
  %D = "xern.elementwise"(%Q, %gate) {op_kind = "sub"}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>
  %G = "xern.elementwise"(%D, %gate) {op_kind = "mul"}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>
  %Y = "xern.elementwise"(%G, %S) {op_kind = "add"}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>
  "xern.return"(%Y)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>) -> ()
}) {sym_name = "elementwise_reduce"} : () -> ()
