// RUN: cerebras-hlo-opt %s | cerebras-hlo-opt | FileCheck %s
//
// Round-trip smoke test for the Fabric dialect.

// CHECK-LABEL: fabric.program dims [11, 6]
fabric.program dims [11, 6] {
  // CHECK: fabric.rect shape [1, 1]
  fabric.rect shape [1, 1] {
    // CHECK: fabric.dist "A" : <f32, [14, 14]>
    %a = fabric.dist "A" : !fabric.dtensor<f32, [14, 14]>
    %b = fabric.dist "B" : !fabric.dtensor<f32, [14, 14]>
    // CHECK: fabric.kernel @gemm
    %c = fabric.kernel @gemm(%a, %b)
        : (!fabric.dtensor<f32, [14, 14]>, !fabric.dtensor<f32, [14, 14]>)
        -> !fabric.dtensor<f32, [14, 14]>
    // CHECK: fabric.collect "C"
    fabric.collect "C", %c : !fabric.dtensor<f32, [14, 14]>
    fabric.yield
  }
}
