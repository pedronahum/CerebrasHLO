// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// The P2 front door for the ternary elementwise ops `xern.select` and
// `xern.clamp`. X fans out to the gemm and the select — a non-linear graph.

// CHECK: fabric.program dims
// CHECK-DAG: fabric.kernel @gemm
// CHECK-DAG: fabric.kernel @clamp
// CHECK-DAG: fabric.kernel @select
// CHECK-DAG: fabric.collect "Y"
"xern.kernel"() ({
^entry(%X:    !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>,
       %W:    !xern.tensor<[#xern.index<"D", 16>, #xern.index<"E", 16>], f32>,
       %lo:   !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>,
       %hi:   !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>,
       %gate: !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>):
  %S = "xern.contract"(%X, %W) {contracted_indices = ["D"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>,
         !xern.tensor<[#xern.index<"D", 16>, #xern.index<"E", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>
  %C = "xern.clamp"(%lo, %S, %hi)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>
  %Y = "xern.select"(%gate, %C, %X)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>
  "xern.return"(%Y)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>) -> ()
}) {sym_name = "select_clamp"} : () -> ()
