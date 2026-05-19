// A small RoPE + activation graph in Xern MLIR, exercising `xat.rope_apply`
// and the parametrised `xern.unary` activation kernel:
//   Q  = X @ Wq            [16,16] @ [16,16]    -> [16,16]
//   Qr = rope(Q, cos, sin) rotate-half RoPE      -> [16,16]
//   Ex = tanh(Qr)          xern.unary op_kind=tanh
//   Sg = silu(Q)           xern.unary op_kind=silu
//   Y  = Ex + Sg           elementwise add
// Q fans out to the rope and the silu — a non-linear graph, so the generic
// graph composer places each of the 5 ops on its own PE rectangle.
"xern.kernel"() ({
^entry(%X:   !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>,
       %Wq:  !xern.tensor<[#xern.index<"D", 16>, #xern.index<"E", 16>], f32>,
       %cos: !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>,
       %sin: !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>):
  %Q = "xern.contract"(%X, %Wq) {contracted_indices = ["D"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>,
         !xern.tensor<[#xern.index<"D", 16>, #xern.index<"E", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>
  %Qr = "xat.rope_apply"(%Q, %cos, %sin)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>
  %Ex = "xern.unary"(%Qr) {op_kind = "tanh"}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>
  %Sg = "xern.unary"(%Q) {op_kind = "silu"}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>
  %Y = "xern.elementwise"(%Ex, %Sg) {op_kind = "add"}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>
  "xern.return"(%Y)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>) -> ()
}) {sym_name = "rope"} : () -> ()
