// A small gated-softmax graph in Xern MLIR exercising the `xern.reduce`
// (softmax) and `xern.elementwise` (sub/mul/add) ops:
//   S = X @ W;  P = softmax(S);  D = P - gate;  G = D * gate;  Y = G + S
// S fans out to the softmax and the residual add, so this is a non-linear
// graph -> the generic graph composer places each of the 5 ops on its own
// PE rectangle.
"xern.kernel"() ({
^entry(%X:    !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
       %W:    !xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>,
       %gate: !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>):
  %S = "xern.contract"(%X, %W) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
         !xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>
  %P = "xern.reduce"(%S) {kind = 4 : i32, over_indices = ["N"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>
  %D = "xern.elementwise"(%P, %gate) {op_kind = "sub"}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>
  %G = "xern.elementwise"(%D, %gate) {op_kind = "mul"}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>
  %Y = "xern.elementwise"(%G, %S) {op_kind = "add"}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>
  "xern.return"(%Y)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>) -> ()
}) {sym_name = "softmax_gate"} : () -> ()
