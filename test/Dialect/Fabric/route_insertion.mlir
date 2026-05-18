// RUN: cerebras-hlo-opt --fabric-route-insertion --fabric-schedule \
// RUN:   --fabric-allocate-colors %s | FileCheck %s
//
// The second rectangle's kernel consumes the first rectangle's result.
// Route insertion legalizes the cross-rectangle reference into a
// fabric.route; the scheduler windows it [stage 0, stage 1); the color
// allocator colors it (DESIGN.md §5.1, §5.5, §5.3).

fabric.program dims [11, 6] {
  // CHECK: %[[X:.*]] = fabric.rect shape [4, 4]
  %x = fabric.rect shape [4, 4] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [16, 16]>
    %b = fabric.dist "B" : !fabric.dtensor<f32, [16, 16]>
    %r = fabric.kernel @gemm(%a, %b)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16, 16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.yield %r : !fabric.dtensor<f32, [16, 16]>
  } -> !fabric.dtensor<f32, [16, 16]>
  // CHECK: %[[R:.*]] = fabric.route %[[X]] window [0, 1] color 0
  // CHECK: fabric.rect shape [4, 4]
  fabric.rect shape [4, 4] {
    %c = fabric.dist "C" : !fabric.dtensor<f32, [16, 16]>
    // CHECK: fabric.kernel @gemm(%[[R]], %{{.*}})
    %r2 = fabric.kernel @gemm(%x, %c)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16, 16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.collect "Y", %r2 : !fabric.dtensor<f32, [16, 16]>
    fabric.yield
  }
}
