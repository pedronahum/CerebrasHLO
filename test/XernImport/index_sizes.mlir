// RUN: cerebras-hlo-opt --xern-to-fabric='index-sizes=M=8,K=4,N=16' %s \
// RUN:   | FileCheck %s
//
// Monomorphisation. A CSL kernel is fixed-size, so every tensor index needs a
// concrete size. A shape-polymorphic dump — XERN named indices left dynamic
// (size -1), here a kernel library with no concrete entry point — is bound by
// the `--index-sizes` option: each free index name maps to its deployment
// size, and the dtensors come out concrete.

// CHECK: fabric.program
// CHECK: fabric.dist "g0" : <f32, [8, 4]>
// CHECK: fabric.dist "g1" : <f32, [4, 16]>
// CHECK: fabric.kernel @gemm(%0, %1) : (!fabric.dtensor<f32, [8, 4]>, !fabric.dtensor<f32, [4, 16]>) -> !fabric.dtensor<f32, [8, 16]>
// CHECK: fabric.collect "Y"
"xern.kernel"() <{sym_name = "matmul"}> ({
^entry(%A: !xern.tensor<[<"M", -1>, <"K", -1>], f32>,
       %B: !xern.tensor<[<"K", -1>, <"N", -1>], f32>):
  %C = "xern.contract"(%A, %B) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", -1>, <"K", -1>], f32>,
         !xern.tensor<[<"K", -1>, <"N", -1>], f32>)
      -> !xern.tensor<[<"M", -1>, <"N", -1>], f32>
  "xern.return"(%C) : (!xern.tensor<[<"M", -1>, <"N", -1>], f32>) -> ()
}) : () -> ()
