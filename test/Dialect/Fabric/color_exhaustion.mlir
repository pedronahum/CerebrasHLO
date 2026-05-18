// RUN: cerebras-hlo-opt --fabric-allocate-colors="max-colors=2" \
// RUN:   --verify-diagnostics %s
//
// Three routes all overlap at stage 0 — they need 3 distinct colors, but the
// budget is 2. Color exhaustion is a typed, source-mapped error (§5.3).

fabric.program dims [16, 16] {
  fabric.rect shape [1, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [4, 4]>
    %r0 = fabric.route %a window [0, 9]
        : !fabric.dtensor<f32, [4, 4]> -> !fabric.dtensor<f32, [4, 4]>
    %r1 = fabric.route %a window [0, 9]
        : !fabric.dtensor<f32, [4, 4]> -> !fabric.dtensor<f32, [4, 4]>
    // expected-error @+1 {{color allocation failed}}
    %r2 = fabric.route %a window [0, 9]
        : !fabric.dtensor<f32, [4, 4]> -> !fabric.dtensor<f32, [4, 4]>
    fabric.collect "C", %r2 : !fabric.dtensor<f32, [4, 4]>
    fabric.yield
  }
}
