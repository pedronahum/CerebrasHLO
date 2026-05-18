// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// The P2 front door preserves the element type: a bf16 Xern matmul lowers to
// bf16 Fabric dtensors (bf16 is a host-boundary dtype, DESIGN §5.4 — the
// device still computes f32).

// CHECK: fabric.dist "g0" : <bf16,
// CHECK: fabric.kernel @gemm
// CHECK: fabric.collect "Y", %{{.*}} : <bf16,
"xern.kernel"() ({
^entry(%A: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"K", 16>], bf16>,
       %B: !xern.tensor<[#xern.index<"K", 16>, #xern.index<"N", 16>], bf16>):
  %C = "xern.contract"(%A, %B) {contracted_indices = ["K"]}
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"K", 16>], bf16>,
         !xern.tensor<[#xern.index<"K", 16>, #xern.index<"N", 16>], bf16>)
      -> !xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], bf16>
  "xern.return"(%C)
      : (!xern.tensor<[#xern.index<"M", 16>, #xern.index<"N", 16>], bf16>) -> ()
}) {sym_name = "matmul_bf16"} : () -> ()
