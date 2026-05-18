// A transformer FFN block in Xern MLIR with bf16 tensors: y = gelu(x@W1)@W2.
// bf16 is a host-boundary dtype (DESIGN §5.4) — the manifest records it per
// tensor, the runner rounds inputs / narrows outputs, and the device CSL
// computes in f32 regardless. The bf16 dtensors route the program to the
// generic graph composer.
"xern.kernel"() ({
^entry(%X:  !xern.tensor<[#xern.index<"M", 16>, #xern.index<"K", 16>], bf16>,
       %W1: !xern.tensor<[#xern.index<"K", 16>, #xern.index<"H", 32>], bf16>,
       %W2: !xern.tensor<[#xern.index<"H", 32>, #xern.index<"N", 16>], bf16>):
  %H1 = "xern.contract"(%X, %W1) {contracted_indices = ["K"]}
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"K", 16>], bf16>,
         !xern.tensor<[#xern.index<"K", 16>, #xern.index<"H", 32>], bf16>)
      -> !xern.tensor<[#xern.index<"M", 16>, #xern.index<"H", 32>], bf16>
  %H2 = "xern.gelu"(%H1)
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"H", 32>], bf16>)
      -> !xern.tensor<[#xern.index<"M", 16>, #xern.index<"H", 32>], bf16>
  %Y = "xern.contract"(%H2, %W2) {contracted_indices = ["H"]}
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"H", 32>], bf16>,
         !xern.tensor<[#xern.index<"H", 32>, #xern.index<"N", 16>], bf16>)
      -> !xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], bf16>
  "xern.return"(%Y)
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], bf16>) -> ()
}) {sym_name = "ffn_block_bf16"} : () -> ()
