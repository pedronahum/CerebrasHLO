// The fabric-placement pass assigns an `origin` to every unplaced rectangle.
// Run: cerebras-hlo-opt --fabric-placement placement.mlir
//
// Expected: the rectangle gains `origin [0, 0]` (P1 single-rectangle
// placement at the fabric origin — DESIGN.md §5.2).

fabric.program dims [11, 6] {
  fabric.rect shape [1, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [16, 16]>
    %b = fabric.dist "B" : !fabric.dtensor<f32, [16, 16]>
    %c = fabric.kernel @gemm(%a, %b)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16, 16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.collect "C", %c : !fabric.dtensor<f32, [16, 16]>
    fabric.yield
  }
}
