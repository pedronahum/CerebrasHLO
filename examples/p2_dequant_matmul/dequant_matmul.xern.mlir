// A weight-only-dequantised matmul in Xern MLIR:
//   y = lhs @ ((W_quant - zero_point) * scale)
// `xat.dequant_matmul` decomposes at the importer into 5 small kernels
// (broadcast×2, sub, mul, gemm) — the graph composer places each on its
// own PE rectangle. scalar scale + zero_point (the per-tensor symmetric
// case); per-channel scales are also accepted by the broadcast.
"xern.kernel"() ({
^entry(%X:  !xern.tensor<[#xern.index<"M", 16>, #xern.index<"K", 16>], f32>,
       %Wq: !xern.tensor<[#xern.index<"K", 16>, #xern.index<"N", 16>], f32>,
       %s:  !xern.tensor<[], f32>,
       %zp: !xern.tensor<[], f32>):
  %y = "xat.dequant_matmul"(%X, %Wq, %s, %zp) {group_size = 0 : i64}
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"K", 16>], f32>,
         !xern.tensor<[#xern.index<"K", 16>, #xern.index<"N", 16>], f32>,
         !xern.tensor<[], f32>,
         !xern.tensor<[], f32>)
      -> !xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>
  "xern.return"(%y)
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>) -> ()
}) {sym_name = "dequant_matmul"} : () -> ()
