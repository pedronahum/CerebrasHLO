// RUN: cerebras-hlo-opt --xern-to-fabric='gemm-grid=4' %s | FileCheck %s
// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s --check-prefix=FLAT
//
// Spatial lowering. With `--gemm-grid=P`, a standalone matmul is emitted on a
// PxP PE rectangle running the SUMMA template — the CSL emitter selects the
// spatial GEMM for a square P>1 rectangle. Without the flag the matmul stays
// a single-PE [1,1] kernel (the default — no regression).

// CHECK: fabric.program
// CHECK: fabric.rect shape [4, 4]
// CHECK: fabric.kernel @gemm

// FLAT: fabric.rect shape [1, 1]
// FLAT: fabric.kernel @gemm
"xern.kernel"() <{sym_name = "matmul"}> ({
^entry(%A: !xern.tensor<[<"M", 16>, <"K", 16>], f32>,
       %B: !xern.tensor<[<"K", 16>, <"N", 16>], f32>):
  %C = "xern.contract"(%A, %B) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 16>, <"K", 16>], f32>,
         !xern.tensor<[<"K", 16>, <"N", 16>], f32>)
      -> !xern.tensor<[<"M", 16>, <"N", 16>], f32>
  "xern.return"(%C) : (!xern.tensor<[<"M", 16>, <"N", 16>], f32>) -> ()
}) : () -> ()
