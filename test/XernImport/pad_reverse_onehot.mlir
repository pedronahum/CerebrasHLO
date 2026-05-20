// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// The remaining shape ops — `xern.pad`, `xern.reverse`, `xern.one_hot` —
// lower to single-PE @pad / @reverse / @one_hot kernels carrying the
// per-op parameters as kernel attributes. The pad's `padding_value` is a
// `xern.constant` scalar; its value is baked into the @pad kernel.

// CHECK: fabric.program dims
// CHECK-DAG: fabric.kernel @pad({{.*}}) {pad_params = array<i64: 1, 1, 2, 2>, pad_value = 7.000000e+00
// CHECK-DAG: fabric.kernel @reverse({{.*}}) {reverse_flip = array<i64: 0, 1>, reverse_in_shape = array<i64: 8, 8>
// CHECK-DAG: fabric.kernel @one_hot({{.*}}) {num_classes = 4 : i64}
// CHECK-DAG: fabric.collect "Y"
"xern.kernel"() ({
^entry(%X:      !xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>,
       %labels: !xern.tensor<[#xern.index<"L", 4>], f32>):
  %pv = "xern.constant"() {value = dense<7.0> : tensor<f32>}
      : () -> !xern.tensor<[], f32>
  %P = "xern.pad"(%X, %pv)
      {edge_padding_low = [1, 2], edge_padding_high = [1, 2],
       interior_padding = [0, 0]}
      : (!xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>,
         !xern.tensor<[], f32>)
      -> !xern.tensor<[#xern.index<"Tp", 10>, #xern.index<"Dp", 12>], f32>
  %R = "xern.reverse"(%X) {dimensions = [1]}
      : (!xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>)
      -> !xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>
  %H = "xern.one_hot"(%labels)
      {num_classes = 4 : i64, axis = 1 : i64, element_type = f32}
      : (!xern.tensor<[#xern.index<"L", 4>], f32>)
      -> !xern.tensor<[#xern.index<"L", 4>, #xern.index<"C", 4>], f32>
  "xern.return"(%R)
      : (!xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>) -> ()
}) {sym_name = "shape_ops_extra"} : () -> ()
