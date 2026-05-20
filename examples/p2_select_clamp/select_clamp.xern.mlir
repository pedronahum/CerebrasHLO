// A select + clamp + gemm graph in Xern MLIR exercising the ternary
// elementwise ops:
//   S = X @ W                       [16,16] @ [16,16] -> [16,16]
//   C = clamp(lo, S, hi)            elementwise clamp -> [16,16]
//   Y = select(gate, C, X)          predicated select -> [16,16]
// X fans out to the gemm and the select — a non-linear graph, so the
// generic graph composer places each of the 3 ops on its own PE rectangle.
"xern.kernel"() ({
^entry(%X:    !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>,
       %W:    !xern.tensor<[#xern.index<"D", 16>, #xern.index<"E", 16>], f32>,
       %lo:   !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>,
       %hi:   !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>,
       %gate: !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>):
  %S = "xern.contract"(%X, %W) {contracted_indices = ["D"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>,
         !xern.tensor<[#xern.index<"D", 16>, #xern.index<"E", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>
  %C = "xern.clamp"(%lo, %S, %hi)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>
  %Y = "xern.select"(%gate, %C, %X)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>
  "xern.return"(%Y)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"E", 16>], f32>) -> ()
}) {sym_name = "select_clamp"} : () -> ()
