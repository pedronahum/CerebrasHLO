// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// `xat.fused_norm_residual_matmul(x, residual, gamma, beta, weight)
// {norm_kind, epsilon}` decomposes into add + (rmsnorm | layernorm) +
// contract. Two variants here exercise both norm_kinds.

// CHECK: fabric.program dims
// CHECK-NOT: fused_norm_residual_matmul
// CHECK-DAG: fabric.kernel @add
// CHECK-DAG: fabric.kernel @rmsnorm
// CHECK-DAG: fabric.kernel @layernorm
// CHECK-DAG: fabric.kernel @gemm
// CHECK-DAG: fabric.collect "Y"
"xern.kernel"() ({
^entry(%x:  !xern.tensor<[#xern.index<"M", 8>, #xern.index<"H", 8>], f32>,
       %r:  !xern.tensor<[#xern.index<"M", 8>, #xern.index<"H", 8>], f32>,
       %g:  !xern.tensor<[#xern.index<"H", 8>], f32>,
       %b:  !xern.tensor<[#xern.index<"H", 8>], f32>,
       %W:  !xern.tensor<[#xern.index<"H", 8>, #xern.index<"N", 8>], f32>):
  %a = "xat.fused_norm_residual_matmul"(%x, %r, %g, %b, %W)
      {norm_kind = "rmsnorm", epsilon = 1.0e-5 : f32}
      : (!xern.tensor<[#xern.index<"M", 8>, #xern.index<"H", 8>], f32>,
         !xern.tensor<[#xern.index<"M", 8>, #xern.index<"H", 8>], f32>,
         !xern.tensor<[#xern.index<"H", 8>], f32>,
         !xern.tensor<[#xern.index<"H", 8>], f32>,
         !xern.tensor<[#xern.index<"H", 8>, #xern.index<"N", 8>], f32>)
      -> !xern.tensor<[#xern.index<"M", 8>, #xern.index<"N", 8>], f32>
  %b2 = "xat.fused_norm_residual_matmul"(%x, %r, %g, %b, %W)
      {norm_kind = "layernorm", epsilon = 1.0e-5 : f32}
      : (!xern.tensor<[#xern.index<"M", 8>, #xern.index<"H", 8>], f32>,
         !xern.tensor<[#xern.index<"M", 8>, #xern.index<"H", 8>], f32>,
         !xern.tensor<[#xern.index<"H", 8>], f32>,
         !xern.tensor<[#xern.index<"H", 8>], f32>,
         !xern.tensor<[#xern.index<"H", 8>, #xern.index<"N", 8>], f32>)
      -> !xern.tensor<[#xern.index<"M", 8>, #xern.index<"N", 8>], f32>
  %y = "xern.add"(%a, %b2)
      : (!xern.tensor<[#xern.index<"M", 8>, #xern.index<"N", 8>], f32>,
         !xern.tensor<[#xern.index<"M", 8>, #xern.index<"N", 8>], f32>)
      -> !xern.tensor<[#xern.index<"M", 8>, #xern.index<"N", 8>], f32>
  "xern.return"(%y)
      : (!xern.tensor<[#xern.index<"M", 8>, #xern.index<"N", 8>], f32>) -> ()
}) {sym_name = "norm_resid"} : () -> ()
