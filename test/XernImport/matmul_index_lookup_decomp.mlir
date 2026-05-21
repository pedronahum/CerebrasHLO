// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// `xat.matmul_with_index_lookup_add(lhs, rhs, table, indices)` decomposes
// into contract + gather (embedding-lookup pattern) + elementwise add.

// CHECK: fabric.program dims
// CHECK-NOT: matmul_with_index_lookup_add
// CHECK-DAG: fabric.kernel @gemm
// CHECK-DAG: fabric.kernel @gather
// CHECK-DAG: fabric.kernel @add
// CHECK-DAG: fabric.collect "Y"
"xern.kernel"() ({
^entry(%X:    !xern.tensor<[#xern.index<"M", 8>, #xern.index<"K", 8>], f32>,
       %W:    !xern.tensor<[#xern.index<"K", 8>, #xern.index<"N", 8>], f32>,
       %tab:  !xern.tensor<[#xern.index<"V", 16>, #xern.index<"N", 8>], f32>,
       %ids:  !xern.tensor<[#xern.index<"M", 8>], i32>):
  %y = "xat.matmul_with_index_lookup_add"(%X, %W, %tab, %ids)
      : (!xern.tensor<[#xern.index<"M", 8>, #xern.index<"K", 8>], f32>,
         !xern.tensor<[#xern.index<"K", 8>, #xern.index<"N", 8>], f32>,
         !xern.tensor<[#xern.index<"V", 16>, #xern.index<"N", 8>], f32>,
         !xern.tensor<[#xern.index<"M", 8>], i32>)
      -> !xern.tensor<[#xern.index<"M", 8>, #xern.index<"N", 8>], f32>
  "xern.return"(%y)
      : (!xern.tensor<[#xern.index<"M", 8>, #xern.index<"N", 8>], f32>) -> ()
}) {sym_name = "mil"} : () -> ()
