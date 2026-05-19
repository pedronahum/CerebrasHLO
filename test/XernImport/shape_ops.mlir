// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// The P2 front door for the shape ops — `xern.reshape`, `xern.broadcast`
// and `xern.transpose` lower to single-PE @reshape / @broadcast /
// @transpose graph-composer kernels. The broadcast branch joins the gemm
// at the add, so this is a non-linear graph.

// CHECK: fabric.program dims
// CHECK-DAG: fabric.kernel @reshape
// CHECK-DAG: fabric.kernel @gemm
// CHECK-DAG: fabric.kernel @broadcast
// CHECK-DAG: fabric.kernel @add
// CHECK-DAG: fabric.kernel @transpose
// CHECK-DAG: fabric.collect "Y"
// the generic graph composer places each of the 5 ops on its own PE.
"xern.kernel"() ({
^entry(%X:    !xern.tensor<[#xern.index<"A", 4>, #xern.index<"B", 64>], f32>,
       %W:    !xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>,
       %bias: !xern.tensor<[#xern.index<"N", 16>], f32>):
  %Xf = "xern.reshape"(%X)
      : (!xern.tensor<[#xern.index<"A", 4>, #xern.index<"B", 64>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %S = "xern.contract"(%Xf, %W) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
         !xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>
  %Bb = "xern.broadcast"(%bias) {added_indices = ["T"]}
      : (!xern.tensor<[#xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>
  %Sb = "xern.elementwise"(%S, %Bb) {op_kind = "add"}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>
  %Y = "xern.transpose"(%Sb) {permutation = [1, 0]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"N", 16>, #xern.index<"T", 16>], f32>
  "xern.return"(%Y)
      : (!xern.tensor<[#xern.index<"N", 16>, #xern.index<"T", 16>], f32>) -> ()
}) {sym_name = "shape_ops"} : () -> ()
