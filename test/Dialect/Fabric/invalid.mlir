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

// -----

// A fabric.relayout may only change the layout — never the logical shape.
fabric.program dims [8, 8] {
  fabric.rect shape [1, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [4, 4]>
    // expected-error @+1 {{relayout must preserve the logical shape}}
    %r = fabric.relayout %a
       : !fabric.dtensor<f32, [4, 4]> -> !fabric.dtensor<f32, [8, 8]>
    fabric.collect "Y", %r : !fabric.dtensor<f32, [8, 8]>
    fabric.yield
  }
}
