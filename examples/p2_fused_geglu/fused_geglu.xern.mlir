// A fused GeGLU MLP block in Xern MLIR:
//   y = (gelu(x @ wg) * (x @ wv)) @ wd
// `xat.fused_geglu` decomposes at the importer into 5 graph-composer
// kernels (contract, gelu, contract, mul, contract); x fans out to two
// projections, a non-linear graph the generic composer handles.
"xern.kernel"() ({
^entry(%x:  !xern.tensor<[#xern.index<"M", 16>, #xern.index<"K", 16>], f32>,
       %wg: !xern.tensor<[#xern.index<"K", 16>, #xern.index<"H", 16>], f32>,
       %wv: !xern.tensor<[#xern.index<"K", 16>, #xern.index<"H", 16>], f32>,
       %wd: !xern.tensor<[#xern.index<"H", 16>, #xern.index<"N", 16>], f32>):
  %y = "xat.fused_geglu"(%x, %wg, %wv, %wd)
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"K", 16>], f32>,
         !xern.tensor<[#xern.index<"K", 16>, #xern.index<"H", 16>], f32>,
         !xern.tensor<[#xern.index<"K", 16>, #xern.index<"H", 16>], f32>,
         !xern.tensor<[#xern.index<"H", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>
  "xern.return"(%y)
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>) -> ()
}) {sym_name = "fused_geglu"} : () -> ()
