// A fused-QKV graph in Xern MLIR exercising `xern.slice` and
// `xern.concatenate`:
//   QKV = X @ Wqkv          [16,16] @ [16,48]   -> [16,48]
//   Q   = slice(QKV[:, 0:16])                    -> [16,16]
//   K   = slice(QKV[:, 16:32])                   -> [16,16]
//   G   = Q + K             elementwise add      -> [16,16]
//   Y   = concat(G, K)      along the feature dim -> [16,32]
// QKV fans out to the two slices — a non-linear graph, so the generic
// graph composer places each of the 5 ops on its own PE rectangle.
"xern.kernel"() ({
^entry(%X:    !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
       %Wqkv: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"F", 48>], f32>):
  %QKV = "xern.contract"(%X, %Wqkv) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
         !xern.tensor<[#xern.index<"M", 16>, #xern.index<"F", 48>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"F", 48>], f32>
  %Q = "xern.slice"(%QKV)
      {start_indices = [0, 0], limit_indices = [16, 16], strides = [1, 1]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"F", 48>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %K = "xern.slice"(%QKV)
      {start_indices = [0, 16], limit_indices = [16, 32], strides = [1, 1]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"F", 48>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %G = "xern.elementwise"(%Q, %K) {op_kind = "add"}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %Y = "xern.concatenate"(%G, %K) {dimension = 1 : i64}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"P", 32>], f32>
  "xern.return"(%Y)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"P", 32>], f32>) -> ()
}) {sym_name = "qkv_split"} : () -> ()
