// CerebrasHLO P1 vertical slice — single-PE GEMM with bf16 operands.
// Exercises the §5.4 precision policy: bf16 is widened to f32 on the device.
fabric.program dims [8, 3] {
  fabric.rect shape [1, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<bf16, [16, 16]>
    %b = fabric.dist "B" : !fabric.dtensor<bf16, [16, 16]>
    %c = fabric.kernel @gemm(%a, %b)
        : (!fabric.dtensor<bf16, [16, 16]>, !fabric.dtensor<bf16, [16, 16]>)
        -> !fabric.dtensor<bf16, [16, 16]>
    fabric.collect "C", %c : !fabric.dtensor<bf16, [16, 16]>
    fabric.yield
  }
}
