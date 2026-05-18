// An MLP-block fragment in Xern MLIR (generic op form) at the interception
// point — a matmul followed by an RMS norm. This is what XERN's dump hook
// emits (DESIGN.md §10); the --xern-to-fabric front door lowers it to a
// 2-rectangle Fabric program, which the composer turns into on-fabric CSL.
"xern.kernel"() ({
^entry(%A: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"K", 16>], f32>,
       %B: !xern.tensor<[#xern.index<"K", 16>, #xern.index<"N", 16>], f32>,
       %G: !xern.tensor<[#xern.index<"N", 16>], f32>):
  %C = "xern.contract"(%A, %B) {contracted_indices = ["K"]}
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"K", 16>], f32>,
         !xern.tensor<[#xern.index<"K", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>
  %Y = "xern.rmsnorm"(%C, %G)
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>,
         !xern.tensor<[#xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>
  "xern.return"(%Y)
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>) -> ()
}) {sym_name = "mlp_block"} : () -> ()
