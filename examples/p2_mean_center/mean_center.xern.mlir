// A mean-centering graph in Xern MLIR exercising a rank-reducing
// `xern.reduce` and the trailing-axis `xern.broadcast`:
//   mu  = reduce(X, mean, over D)   [16,16] -> [16]   (per-row mean)
//   mub = broadcast(mu)             [16]    -> [16,16] (mean back over D)
//   Y   = X - mub                   elementwise sub    -> [16,16]
// X fans out to the reduce and the subtraction — a non-linear graph, so
// the generic graph composer places each of the 3 ops on its own PE.
"xern.kernel"() ({
^entry(%X: !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>):
  %mu = "xern.reduce"(%X) {kind = 1 : i32, over_indices = ["D"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>], f32>
  %mub = "xern.broadcast"(%mu) {added_indices = ["D"]}
      : (!xern.tensor<[#xern.index<"T", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %Y = "xern.elementwise"(%X, %mub) {op_kind = "sub"}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  "xern.return"(%Y)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>) -> ()
}) {sym_name = "mean_center"} : () -> ()
