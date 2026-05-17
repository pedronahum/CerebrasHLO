// A matmul in Xern MLIR (generic op form) at the interception point — what
// XERN's dump hook will emit (DESIGN.md §10). 16x16 f32.
"xern.kernel"() ({
^entry(%A: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"K", 16>], f32>,
       %B: !xern.tensor<[#xern.index<"K", 16>, #xern.index<"N", 16>], f32>):
  %C = "xern.contract"(%A, %B) {contracted_indices = ["K"]}
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"K", 16>], f32>,
         !xern.tensor<[#xern.index<"K", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>
  "xern.return"(%C)
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>) -> ()
}) {sym_name = "matmul"} : () -> ()
