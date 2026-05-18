// RUN: cerebras-hlo-opt --split-input-file %s | FileCheck %s
// RUN: cerebras-hlo-opt --split-input-file --fabric-redist-legalize %s \
// RUN:   | FileCheck %s --check-prefix=LEGAL
//
// The fabric.relayout op and the redist-legalisation pass (DESIGN.md §17.3,
// §17.5 step 2). A relayout re-shards a dtensor on-fabric: same element type
// and shape, different layout.

// A non-identity relayout round-trips and survives redist-legalisation — it
// is a real on-fabric re-shard, lowered to spatial routing at §17.5 step 5.
// CHECK-LABEL: fabric.program
// CHECK: fabric.relayout %{{.*}} : <f32, [16, 16]> -> <f32, [16, 16], shard[4, 1]>
// LEGAL-LABEL: fabric.program
// LEGAL: fabric.relayout %{{.*}} : <f32, [16, 16]> -> <f32, [16, 16], shard[4, 1]>
fabric.program dims [16, 3] {
  fabric.rect shape [1, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [16, 16]>
    %r = fabric.relayout %a
       : !fabric.dtensor<f32, [16, 16]>
      -> !fabric.dtensor<f32, [16, 16], shard [4, 1]>
    fabric.collect "Y", %r : !fabric.dtensor<f32, [16, 16], shard [4, 1]>
    fabric.yield
  }
}

// -----

// An identity relayout (source layout == result layout) is a no-op: the
// redist-legalisation pass drops it and rewires uses straight to the source.
// LEGAL-LABEL: fabric.program
// LEGAL-NOT: fabric.relayout
// LEGAL: fabric.collect "Y", %{{.*}} : <f32, [16, 16]>
fabric.program dims [16, 3] {
  fabric.rect shape [1, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [16, 16]>
    %r = fabric.relayout %a
       : !fabric.dtensor<f32, [16, 16]>
      -> !fabric.dtensor<f32, [16, 16]>
    fabric.collect "Y", %r : !fabric.dtensor<f32, [16, 16]>
    fabric.yield
  }
}
