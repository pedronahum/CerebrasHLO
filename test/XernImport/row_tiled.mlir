// RUN: cerebras-hlo-opt --xern-to-fabric='row-tiles=4' %s | FileCheck %s
// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s --check-prefix=FLAT
//
// Row-replicated composed graphs. With `--row-tiles=T` a multi-op graph is
// row-replicated: every activation dtensor gains a `shard [T,1]` layout, so
// the §17 composer spreads the whole graph across T PE bands. Weights stay
// unsharded (replicated onto every band). Without the flag the graph is
// unsharded — single-PE per op (the default, no regression).

// CHECK: fabric.dist "g0" : <f32, [16, 16], shard[4, 1]>
// CHECK: fabric.dist "g1" : <f32, [16, 16]>
// CHECK: fabric.kernel @gemm{{.*}}-> !fabric.dtensor<f32, [16, 16], shard[4, 1]>
// CHECK: fabric.dist "g2" : <f32, [16]>
// CHECK: fabric.kernel @rmsnorm{{.*}}-> !fabric.dtensor<f32, [16, 16], shard[4, 1]>

// FLAT: fabric.dist "g0" : <f32, [16, 16]>
// FLAT-NOT: shard
"xern.kernel"() <{sym_name = "mlp"}> ({
^entry(%x: !xern.tensor<[<"M", 16>, <"K", 16>], f32>,
       %W: !xern.tensor<[<"K", 16>, <"N", 16>], f32>,
       %g: !xern.tensor<[<"N", 16>], f32>):
  %h = "xern.contract"(%x, %W) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 16>, <"K", 16>], f32>,
         !xern.tensor<[<"K", 16>, <"N", 16>], f32>)
      -> !xern.tensor<[<"M", 16>, <"N", 16>], f32>
  %y = "xern.rmsnorm"(%h, %g)
      : (!xern.tensor<[<"M", 16>, <"N", 16>], f32>,
         !xern.tensor<[<"N", 16>], f32>)
      -> !xern.tensor<[<"M", 16>, <"N", 16>], f32>
  "xern.return"(%y) : (!xern.tensor<[<"M", 16>, <"N", 16>], f32>) -> ()
}) : () -> ()
