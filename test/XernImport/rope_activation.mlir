// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// The P2 front door for RoPE and the unary activations: `xat.rope_apply`
// lowers to the ternary @rope kernel, and a `xern.unary` other than gelu
// to the parametrised @activation kernel carrying its op_kind. Q fans out
// to the rope and the silu — a non-linear graph.

// CHECK: fabric.program dims
// CHECK-DAG: fabric.kernel @gemm
// CHECK-DAG: fabric.kernel @rope
// CHECK-DAG: fabric.kernel @activation({{.*}}) {op_kind = "tanh"}
// CHECK-DAG: fabric.kernel @activation({{.*}}) {op_kind = "silu"}
// CHECK-DAG: fabric.kernel @add
// CHECK-DAG: fabric.collect "Y"
"xern.kernel"() ({
^entry(%X:   !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>,
       %Wq:  !xern.tensor<[#xern.index<"D", 16>, #xern.index<"E", 16>], f32>,
       %cos: !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>,
       %sin: !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>):
  %Q = "xern.contract"(%X, %Wq) {contracted_indices = ["D"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>,
         !xern.tensor<[#xern.index<"D", 16>, #xern.index<"E", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>
  %Qr = "xat.rope_apply"(%Q, %cos, %sin)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>
  %Ex = "xern.unary"(%Qr) {op_kind = "tanh"}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>
  %Sg = "xern.unary"(%Q) {op_kind = "silu"}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>
  %Y = "xern.elementwise"(%Ex, %Sg) {op_kind = "add"}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>
  "xern.return"(%Y)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>) -> ()
}) {sym_name = "rope"} : () -> ()
