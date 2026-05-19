// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
// RUN: cerebras-hlo-opt --xern-to-fabric='row-tiles=2' %s \
// RUN:   | FileCheck %s --check-prefix=OVERRIDE
//
// Automatic layout selection (DESIGN.md §17.2). With no flag the front door
// re-decides the layout from the problem dimensions: a 64-row composed graph
// is row-replicated across T = 4 PE bands (the largest factor of 64 leaving
// each band a >=16-row slab). `--row-tiles` overrides the auto choice.

// CHECK: fabric.kernel @gemm{{.*}}shard[4, 1]
// CHECK: fabric.kernel @gelu{{.*}}shard[4, 1]

// OVERRIDE: fabric.kernel @gemm{{.*}}shard[2, 1]
"xern.kernel"() <{sym_name = "ffn"}> ({
^entry(%x: !xern.tensor<[<"M", 64>, <"K", 16>], f32>,
       %W1: !xern.tensor<[<"K", 16>, <"H", 32>], f32>,
       %W2: !xern.tensor<[<"H", 32>, <"N", 16>], f32>):
  %a = "xern.contract"(%x, %W1) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 64>, <"K", 16>], f32>,
         !xern.tensor<[<"K", 16>, <"H", 32>], f32>)
      -> !xern.tensor<[<"M", 64>, <"H", 32>], f32>
  %g = "xern.gelu"(%a)
      : (!xern.tensor<[<"M", 64>, <"H", 32>], f32>)
      -> !xern.tensor<[<"M", 64>, <"H", 32>], f32>
  %y = "xern.contract"(%g, %W2) <{contracted_indices = ["H"]}>
      : (!xern.tensor<[<"M", 64>, <"H", 32>], f32>,
         !xern.tensor<[<"H", 32>, <"N", 16>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 16>], f32>
  "xern.return"(%y) : (!xern.tensor<[<"M", 64>, <"N", 16>], f32>) -> ()
}) : () -> ()
