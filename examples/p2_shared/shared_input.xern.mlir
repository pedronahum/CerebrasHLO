// A Xern program with a shared graph input: y = (A @ B) + (A @ C). The input
// A feeds two contracts — the case the front door previously could not lower
// correctly. --xern-to-fabric emits a fabric.dist "g0" for A in each consuming
// rectangle; the composer loads A onto both PEs and the dispatcher routes the
// program to the generic graph composer.
"xern.kernel"() ({
^entry(%A: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"K", 16>], f32>,
       %B: !xern.tensor<[#xern.index<"K", 16>, #xern.index<"N", 16>], f32>,
       %C: !xern.tensor<[#xern.index<"K", 16>, #xern.index<"N", 16>], f32>):
  %P = "xern.contract"(%A, %B) {contracted_indices = ["K"]}
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"K", 16>], f32>,
         !xern.tensor<[#xern.index<"K", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>
  %Q = "xern.contract"(%A, %C) {contracted_indices = ["K"]}
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"K", 16>], f32>,
         !xern.tensor<[#xern.index<"K", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>
  %Y = "xern.add"(%P, %Q)
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>,
         !xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>
  "xern.return"(%Y)
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>) -> ()
}) {sym_name = "shared_input"} : () -> ()
