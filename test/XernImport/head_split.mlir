// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// The P2 front door for an N-D `xern.transpose`: a rank-4 head-split
// layout swap [B,S,H,D] -> [B,H,S,D] lowers to the @transpose kernel,
// which carries the permutation and the original input shape. Xt fans
// out to the two projections, a non-linear graph.

// CHECK: fabric.program dims
// CHECK-DAG: fabric.kernel @transpose({{.*}}) {transpose_in_shape = array<i64: 2, 8, 4, 8>, transpose_perm = array<i64: 0, 2, 1, 3>}
// CHECK-DAG: fabric.kernel @gemm
// CHECK-DAG: fabric.kernel @add
// CHECK-DAG: fabric.collect "Y"
"xern.kernel"() ({
^entry(%X:  !xern.tensor<[#xern.index<"B", 2>, #xern.index<"S", 8>,
                          #xern.index<"H", 4>, #xern.index<"D", 8>], f32>,
       %W1: !xern.tensor<[#xern.index<"D", 8>, #xern.index<"E", 8>], f32>,
       %W2: !xern.tensor<[#xern.index<"D", 8>, #xern.index<"E", 8>], f32>):
  %Xt = "xern.transpose"(%X) {permutation = [0, 2, 1, 3]}
      : (!xern.tensor<[#xern.index<"B", 2>, #xern.index<"S", 8>,
                       #xern.index<"H", 4>, #xern.index<"D", 8>], f32>)
      -> !xern.tensor<[#xern.index<"B", 2>, #xern.index<"H", 4>,
                       #xern.index<"S", 8>, #xern.index<"D", 8>], f32>
  %P1 = "xern.contract"(%Xt, %W1) {contracted_indices = ["D"]}
      : (!xern.tensor<[#xern.index<"B", 2>, #xern.index<"H", 4>,
                       #xern.index<"S", 8>, #xern.index<"D", 8>], f32>,
         !xern.tensor<[#xern.index<"D", 8>, #xern.index<"E", 8>], f32>)
      -> !xern.tensor<[#xern.index<"B", 2>, #xern.index<"H", 4>,
                       #xern.index<"S", 8>, #xern.index<"E", 8>], f32>
  %P2 = "xern.contract"(%Xt, %W2) {contracted_indices = ["D"]}
      : (!xern.tensor<[#xern.index<"B", 2>, #xern.index<"H", 4>,
                       #xern.index<"S", 8>, #xern.index<"D", 8>], f32>,
         !xern.tensor<[#xern.index<"D", 8>, #xern.index<"E", 8>], f32>)
      -> !xern.tensor<[#xern.index<"B", 2>, #xern.index<"H", 4>,
                       #xern.index<"S", 8>, #xern.index<"E", 8>], f32>
  %Y = "xern.elementwise"(%P1, %P2) {op_kind = "add"}
      : (!xern.tensor<[#xern.index<"B", 2>, #xern.index<"H", 4>,
                       #xern.index<"S", 8>, #xern.index<"E", 8>], f32>,
         !xern.tensor<[#xern.index<"B", 2>, #xern.index<"H", 4>,
                       #xern.index<"S", 8>, #xern.index<"E", 8>], f32>)
      -> !xern.tensor<[#xern.index<"B", 2>, #xern.index<"H", 4>,
                       #xern.index<"S", 8>, #xern.index<"E", 8>], f32>
  "xern.return"(%Y)
      : (!xern.tensor<[#xern.index<"B", 2>, #xern.index<"H", 4>,
                       #xern.index<"S", 8>, #xern.index<"E", 8>], f32>) -> ()
}) {sym_name = "head_split"} : () -> ()
