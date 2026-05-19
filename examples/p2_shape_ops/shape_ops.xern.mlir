// A small graph in Xern MLIR exercising the shape ops — `xern.reshape`,
// `xern.broadcast` and `xern.transpose`:
//   Xf = reshape(X)        [4,64]  -> [16,16]   (a flatten/re-tile)
//   S  = Xf @ W            [16,16] @ [16,16]    -> [16,16]
//   Bb = broadcast(bias)   [16]    -> [16,16]   (bias across the rows)
//   Sb = S + Bb            elementwise add      -> [16,16]
//   Y  = transpose(Sb)     [16,16] -> [16,16]
// The broadcast branch joins the gemm at the add — a non-linear graph, so
// the generic graph composer places each of the 5 ops on its own PE.
"xern.kernel"() ({
^entry(%X:    !xern.tensor<[#xern.index<"A", 4>, #xern.index<"B", 64>], f32>,
       %W:    !xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>,
       %bias: !xern.tensor<[#xern.index<"N", 16>], f32>):
  %Xf = "xern.reshape"(%X)
      : (!xern.tensor<[#xern.index<"A", 4>, #xern.index<"B", 64>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %S = "xern.contract"(%Xf, %W) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
         !xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>
  %Bb = "xern.broadcast"(%bias) {added_indices = ["T"]}
      : (!xern.tensor<[#xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>
  %Sb = "xern.elementwise"(%S, %Bb) {op_kind = "add"}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>
  %Y = "xern.transpose"(%Sb) {permutation = [1, 0]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"N", 16>, #xern.index<"T", 16>], f32>
  "xern.return"(%Y)
      : (!xern.tensor<[#xern.index<"N", 16>, #xern.index<"T", 16>], f32>) -> ()
}) {sym_name = "shape_ops"} : () -> ()
