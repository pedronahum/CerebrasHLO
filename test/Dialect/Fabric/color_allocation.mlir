// RUN: cerebras-hlo-opt --fabric-allocate-colors %s | FileCheck %s
//
// Interval-graph color allocation (DESIGN.md §5.3). Routes r0 [0,2) and
// r1 [1,3) overlap and must get distinct colors; r2 [3,5) starts after both
// retire and reuses color 0.

fabric.program dims [16, 16] {
  fabric.rect shape [1, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [4, 4]>
    // CHECK: fabric.route %{{.*}} window [0, 2] color 0
    %r0 = fabric.route %a window [0, 2]
        : !fabric.dtensor<f32, [4, 4]> -> !fabric.dtensor<f32, [4, 4]>
    // CHECK: fabric.route %{{.*}} window [1, 3] color 1
    %r1 = fabric.route %a window [1, 3]
        : !fabric.dtensor<f32, [4, 4]> -> !fabric.dtensor<f32, [4, 4]>
    // CHECK: fabric.route %{{.*}} window [3, 5] color 0
    %r2 = fabric.route %a window [3, 5]
        : !fabric.dtensor<f32, [4, 4]> -> !fabric.dtensor<f32, [4, 4]>
    fabric.collect "C", %r2 : !fabric.dtensor<f32, [4, 4]>
    fabric.yield
  }
}
