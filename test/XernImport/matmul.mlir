// RUN: cerebras-hlo-opt %s | cerebras-hlo-opt | FileCheck %s
//
// A matmul in Xern MLIR at the interception point (DESIGN.md §10), in generic
// op form — what the XERN dump hook will emit. CerebrasHLO parses the xern
// ops generically and the !xern.tensor type via the import dialect (D12).

// CHECK: "xern.kernel"
"xern.kernel"() ({
^entry(%A: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"K", 16>], f32>,
       %B: !xern.tensor<[#xern.index<"K", 16>, #xern.index<"N", 16>], f32>):
  // CHECK: "xern.contract"
  %C = "xern.contract"(%A, %B) {contracted_indices = ["K"]}
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"K", 16>], f32>,
         !xern.tensor<[#xern.index<"K", 16>, #xern.index<"N", 16>], f32>)
      -> !xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>
  "xern.return"(%C)
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], f32>) -> ()
}) {sym_name = "matmul"} : () -> ()
