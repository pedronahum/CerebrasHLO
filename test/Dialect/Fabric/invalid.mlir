// RUN: cerebras-hlo-opt --split-input-file --verify-diagnostics %s
//
// Verifier invariants (DESIGN.md §5.1) produce typed, located diagnostics.

// Invariant 4: a placed rectangle must fit within the program fabric.
fabric.program dims [2, 2] {
  // expected-error @+1 {{placed rectangle exceeds program fabric_dims}}
  fabric.rect shape [4, 4] origin [0, 0] {
    fabric.yield
  }
}

// -----

// Invariant 1: a dtensor-producing op must be anchored to a rectangle.
fabric.program dims [8, 8] {
  // expected-error @+1 {{must be inside a fabric.rect}}
  %a = fabric.dist "A" : !fabric.dtensor<f32, [4, 4]>
}
