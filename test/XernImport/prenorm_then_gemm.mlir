// RUN: cerebras-hlo-opt --xern-to-fabric="gemm-grid=4" %s | FileCheck %s
//
// DESIGN.md §17.5 slice 3 pre-norm shape: leading [1,1] @rmsnorm
// followed by a regular 2N=4 gemm/consumer chain. The slice-3
// distributed emitter strips the prefix into pre_op_kind=6 and
// dispatches the rest as a multi-stage chain.

// CHECK: fabric.program
// CHECK: fabric.rect shape [1, 1]
// CHECK: fabric.kernel @rmsnorm
// CHECK: fabric.relayout {{.*}} : <f32, [16, 16]> -> <f32, [16, 16], shard[4, 4]>
// CHECK: fabric.rect shape [4, 4]
// CHECK: fabric.kernel @gemm
// CHECK: fabric.relayout {{.*}} : <f32, [16, 16], shard[4, 4]> -> <f32, [16, 16]>
// CHECK: fabric.rect shape [1, 1]
// CHECK: fabric.kernel @gelu
// CHECK: fabric.relayout {{.*}} : <f32, [16, 16]> -> <f32, [16, 16], shard[4, 4]>
// CHECK: fabric.rect shape [4, 4]
// CHECK: fabric.kernel @gemm
// CHECK: fabric.relayout {{.*}} : <f32, [16, 16], shard[4, 4]> -> <f32, [16, 16]>
// CHECK: fabric.rect shape [1, 1]
// CHECK: fabric.kernel @add
// CHECK: fabric.collect "Y"
"xern.kernel"() <{sym_name = "prenorm_then_gemm"}> ({
^entry(%X:  !xern.tensor<[<"T", 16>, <"D", 16>], f32>,
       %G:  !xern.tensor<[<"D", 16>], f32>,
       %W1: !xern.tensor<[<"D", 16>, <"H", 16>], f32>,
       %W2: !xern.tensor<[<"H", 16>, <"E", 16>], f32>,
       %R:  !xern.tensor<[<"T", 16>, <"E", 16>], f32>):
  %XN = "xern.rmsnorm"(%X, %G)
      : (!xern.tensor<[<"T", 16>, <"D", 16>], f32>,
         !xern.tensor<[<"D", 16>], f32>)
      -> !xern.tensor<[<"T", 16>, <"D", 16>], f32>
  %H = "xern.contract"(%XN, %W1) <{contracted_indices = ["D"]}>
      : (!xern.tensor<[<"T", 16>, <"D", 16>], f32>,
         !xern.tensor<[<"D", 16>, <"H", 16>], f32>)
      -> !xern.tensor<[<"T", 16>, <"H", 16>], f32>
  %A = "xern.gelu"(%H)
      : (!xern.tensor<[<"T", 16>, <"H", 16>], f32>)
      -> !xern.tensor<[<"T", 16>, <"H", 16>], f32>
  %Y = "xern.contract"(%A, %W2) <{contracted_indices = ["H"]}>
      : (!xern.tensor<[<"T", 16>, <"H", 16>], f32>,
         !xern.tensor<[<"H", 16>, <"E", 16>], f32>)
      -> !xern.tensor<[<"T", 16>, <"E", 16>], f32>
  %Z = "xern.add"(%Y, %R)
      : (!xern.tensor<[<"T", 16>, <"E", 16>], f32>,
         !xern.tensor<[<"T", 16>, <"E", 16>], f32>)
      -> !xern.tensor<[<"T", 16>, <"E", 16>], f32>
  "xern.return"(%Z) : (!xern.tensor<[<"T", 16>, <"E", 16>], f32>) -> ()
}) : () -> ()
