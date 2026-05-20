// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// `xat.scaled_matmul`, `xat.dequant_matmul` and `xat.fused_lora_matmul`
// decompose at the importer into graphs of existing kernels — broadcast,
// elementwise mul/sub/add, contract — so the rest of the front door
// handles them uniformly. The lit test checks that the decompositions
// emit the expected kernels and the original xat ops disappear.

// CHECK: fabric.program dims
// CHECK-NOT: scaled_matmul
// CHECK-NOT: dequant_matmul
// CHECK-NOT: fused_lora_matmul
// CHECK-DAG: fabric.kernel @broadcast
// CHECK-DAG: fabric.kernel @mul
// CHECK-DAG: fabric.kernel @sub
// CHECK-DAG: fabric.kernel @add
// CHECK-DAG: fabric.kernel @gemm
// CHECK-DAG: fabric.collect "Y"
"xern.kernel"() ({
^entry(%X:  !xern.tensor<[#xern.index<"M", 8>, #xern.index<"K", 8>], f32>,
       %W:  !xern.tensor<[#xern.index<"K", 8>, #xern.index<"N", 8>], f32>,
       %A:  !xern.tensor<[#xern.index<"K", 8>, #xern.index<"R", 4>], f32>,
       %B:  !xern.tensor<[#xern.index<"R", 4>, #xern.index<"N", 8>], f32>,
       %Wq: !xern.tensor<[#xern.index<"K", 8>, #xern.index<"N", 8>], f32>,
       %sl: !xern.tensor<[], f32>,
       %sr: !xern.tensor<[], f32>,
       %s:  !xern.tensor<[], f32>,
       %zp: !xern.tensor<[], f32>):
  %sm = "xat.scaled_matmul"(%X, %W, %sl, %sr) {quant_format = "sym"}
      : (!xern.tensor<[#xern.index<"M", 8>, #xern.index<"K", 8>], f32>,
         !xern.tensor<[#xern.index<"K", 8>, #xern.index<"N", 8>], f32>,
         !xern.tensor<[], f32>, !xern.tensor<[], f32>)
      -> !xern.tensor<[#xern.index<"M", 8>, #xern.index<"N", 8>], f32>
  %dm = "xat.dequant_matmul"(%X, %Wq, %s, %zp) {group_size = 0 : i64}
      : (!xern.tensor<[#xern.index<"M", 8>, #xern.index<"K", 8>], f32>,
         !xern.tensor<[#xern.index<"K", 8>, #xern.index<"N", 8>], f32>,
         !xern.tensor<[], f32>, !xern.tensor<[], f32>)
      -> !xern.tensor<[#xern.index<"M", 8>, #xern.index<"N", 8>], f32>
  %lm = "xat.fused_lora_matmul"(%X, %W, %A, %B) {alpha = 0.5 : f32}
      : (!xern.tensor<[#xern.index<"M", 8>, #xern.index<"K", 8>], f32>,
         !xern.tensor<[#xern.index<"K", 8>, #xern.index<"N", 8>], f32>,
         !xern.tensor<[#xern.index<"K", 8>, #xern.index<"R", 4>], f32>,
         !xern.tensor<[#xern.index<"R", 4>, #xern.index<"N", 8>], f32>)
      -> !xern.tensor<[#xern.index<"M", 8>, #xern.index<"N", 8>], f32>
  // Combine the three so the graph composer has a single output.
  %t = "xern.add"(%sm, %dm)
      : (!xern.tensor<[#xern.index<"M", 8>, #xern.index<"N", 8>], f32>,
         !xern.tensor<[#xern.index<"M", 8>, #xern.index<"N", 8>], f32>)
      -> !xern.tensor<[#xern.index<"M", 8>, #xern.index<"N", 8>], f32>
  %y = "xern.add"(%t, %lm)
      : (!xern.tensor<[#xern.index<"M", 8>, #xern.index<"N", 8>], f32>,
         !xern.tensor<[#xern.index<"M", 8>, #xern.index<"N", 8>], f32>)
      -> !xern.tensor<[#xern.index<"M", 8>, #xern.index<"N", 8>], f32>
  "xern.return"(%y)
      : (!xern.tensor<[#xern.index<"M", 8>, #xern.index<"N", 8>], f32>) -> ()
}) {sym_name = "quant_lora"} : () -> ()
