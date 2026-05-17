// Round-trip smoke test for the Fabric dialect.
// Run: cerebras-hlo-opt roundtrip.mlir

fabric.program dims [11, 6] {
  fabric.rect shape [1, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [14, 14]>
    %b = fabric.dist "B" : !fabric.dtensor<f32, [14, 14]>
    %c = fabric.kernel @gemm(%a, %b)
        : (!fabric.dtensor<f32, [14, 14]>, !fabric.dtensor<f32, [14, 14]>)
        -> !fabric.dtensor<f32, [14, 14]>
    fabric.collect "C", %c : !fabric.dtensor<f32, [14, 14]>
    fabric.yield
  }
}
