// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// `xat.fused_geglu(x, w_g, w_v, w_d)` decomposes into 5 existing kernels:
// contract(x, w_g) -> gelu -> contract(x, w_v) -> elementwise mul ->
// contract(gate, w_d). The original xat op disappears.

// CHECK: fabric.program dims
// CHECK-NOT: fused_geglu
// CHECK-DAG: fabric.kernel @gemm
// CHECK-DAG: fabric.kernel @gelu
// CHECK-DAG: fabric.kernel @mul
// CHECK-DAG: fabric.collect "Y"
"xern.kernel"() ({
^entry(%x:  !xern.tensor<[#xern.index<"M", 8>, #xern.index<"K", 8>], f32>,
       %wg: !xern.tensor<[#xern.index<"K", 8>, #xern.index<"H", 16>], f32>,
       %wv: !xern.tensor<[#xern.index<"K", 8>, #xern.index<"H", 16>], f32>,
       %wd: !xern.tensor<[#xern.index<"H", 16>, #xern.index<"N", 8>], f32>):
  %y = "xat.fused_geglu"(%x, %wg, %wv, %wd)
      : (!xern.tensor<[#xern.index<"M", 8>, #xern.index<"K", 8>], f32>,
         !xern.tensor<[#xern.index<"K", 8>, #xern.index<"H", 16>], f32>,
         !xern.tensor<[#xern.index<"K", 8>, #xern.index<"H", 16>], f32>,
         !xern.tensor<[#xern.index<"H", 16>, #xern.index<"N", 8>], f32>)
      -> !xern.tensor<[#xern.index<"M", 8>, #xern.index<"N", 8>], f32>
  "xern.return"(%y)
      : (!xern.tensor<[#xern.index<"M", 8>, #xern.index<"N", 8>], f32>) -> ()
}) {sym_name = "geglu"} : () -> ()
