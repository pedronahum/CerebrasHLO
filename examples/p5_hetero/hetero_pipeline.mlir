// CerebrasHLO — a composed heterogeneous pipeline: @gemm -> @rmsnorm -> @gemm
// (project, normalize, re-project — an MLP-style block). The middle and final
// stages take the streamed intermediate plus a host parameter; the emitter
// threads the tensor width through the stages (16 -> 16 -> 12).
fabric.program dims [12, 3] {
  %c = fabric.rect shape [1, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [16, 24]>
    %b = fabric.dist "B" : !fabric.dtensor<f32, [24, 16]>
    %r = fabric.kernel @gemm(%a, %b)
        : (!fabric.dtensor<f32, [16, 24]>, !fabric.dtensor<f32, [24, 16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.yield %r : !fabric.dtensor<f32, [16, 16]>
  } -> !fabric.dtensor<f32, [16, 16]>
  %d = fabric.rect shape [1, 1] {
    %g1 = fabric.dist "G1" : !fabric.dtensor<f32, [16]>
    %r2 = fabric.kernel @rmsnorm(%c, %g1)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.yield %r2 : !fabric.dtensor<f32, [16, 16]>
  } -> !fabric.dtensor<f32, [16, 16]>
  fabric.rect shape [1, 1] {
    %w2 = fabric.dist "W2" : !fabric.dtensor<f32, [16, 12]>
    %r3 = fabric.kernel @gemm(%d, %w2)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16, 12]>)
        -> !fabric.dtensor<f32, [16, 12]>
    fabric.collect "Y", %r3 : !fabric.dtensor<f32, [16, 12]>
    fabric.yield
  }
}
