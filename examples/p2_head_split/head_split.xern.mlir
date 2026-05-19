// A head-split graph in Xern MLIR exercising an N-D `xern.transpose`:
//   Xt = transpose(X, [0,2,1,3])   [B,S,H,D] -> [B,H,S,D]
//   P1 = Xt @ W1                   [64,8] @ [8,8] -> [64,8]
//   P2 = Xt @ W2                   [64,8] @ [8,8] -> [64,8]
//   Y  = P1 + P2                   elementwise add
// The rank-4 transpose is the attention head-split layout swap (moving the
// head axis ahead of the sequence axis). Xt fans out to the two
// projections — a non-linear graph, so the generic graph composer places
// each of the 4 ops on its own PE rectangle.
"xern.kernel"() ({
^entry(%X:  !xern.tensor<[#xern.index<"B", 2>, #xern.index<"S", 8>,
                          #xern.index<"H", 4>, #xern.index<"D", 8>], f32>,
       %W1: !xern.tensor<[#xern.index<"D", 8>, #xern.index<"E", 8>], f32>,
       %W2: !xern.tensor<[#xern.index<"D", 8>, #xern.index<"E", 8>], f32>):
  %Xt = "xern.transpose"(%X) {permutation = [0, 2, 1, 3]}
      : (!xern.tensor<[#xern.index<"B", 2>, #xern.index<"S", 8>,
                       #xern.index<"H", 4>, #xern.index<"D", 8>], f32>)
      -> !xern.tensor<[#xern.index<"B", 2>, #xern.index<"H", 4>,
                       #xern.index<"S", 8>, #xern.index<"D", 8>], f32>
  %P1 = "xern.contract"(%Xt, %W1) {contracted_indices = ["D"]}
      : (!xern.tensor<[#xern.index<"B", 2>, #xern.index<"H", 4>,
                       #xern.index<"S", 8>, #xern.index<"D", 8>], f32>,
         !xern.tensor<[#xern.index<"D", 8>, #xern.index<"E", 8>], f32>)
      -> !xern.tensor<[#xern.index<"B", 2>, #xern.index<"H", 4>,
                       #xern.index<"S", 8>, #xern.index<"E", 8>], f32>
  %P2 = "xern.contract"(%Xt, %W2) {contracted_indices = ["D"]}
      : (!xern.tensor<[#xern.index<"B", 2>, #xern.index<"H", 4>,
                       #xern.index<"S", 8>, #xern.index<"D", 8>], f32>,
         !xern.tensor<[#xern.index<"D", 8>, #xern.index<"E", 8>], f32>)
      -> !xern.tensor<[#xern.index<"B", 2>, #xern.index<"H", 4>,
                       #xern.index<"S", 8>, #xern.index<"E", 8>], f32>
  %Y = "xern.elementwise"(%P1, %P2) {op_kind = "add"}
      : (!xern.tensor<[#xern.index<"B", 2>, #xern.index<"H", 4>,
                       #xern.index<"S", 8>, #xern.index<"E", 8>], f32>,
         !xern.tensor<[#xern.index<"B", 2>, #xern.index<"H", 4>,
                       #xern.index<"S", 8>, #xern.index<"E", 8>], f32>)
      -> !xern.tensor<[#xern.index<"B", 2>, #xern.index<"H", 4>,
                       #xern.index<"S", 8>, #xern.index<"E", 8>], f32>
  "xern.return"(%Y)
      : (!xern.tensor<[#xern.index<"B", 2>, #xern.index<"H", 4>,
                       #xern.index<"S", 8>, #xern.index<"E", 8>], f32>) -> ()
}) {sym_name = "head_split"} : () -> ()
