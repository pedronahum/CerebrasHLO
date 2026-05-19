// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// SDY ingestion front door (DESIGN.md §10). A sharded matmul dump lowers to a
// `@gemm` whose dtensors stay *unsharded*: CerebrasHLO does not transcribe a
// logical device mesh into a within-wafer layout — the mapping is semantic,
// not mechanical (Cerebras scales by weight streaming + pure data parallelism,
// one layer on the whole wafer). The dropped sharding is recorded as a
// `xern.sharding_intent` attribute so the deliberate drop is auditable.
//
// `g0` is FSDP (data-parallel) on the `data` axis; `g1` is a tensor-parallel
// `model`-axis shard of the weight. Both are classified and dropped.

// CHECK: fabric.program
// CHECK-SAME: xern.sharding_intent
// CHECK-SAME: arg = "g0"
// CHECK-SAME: class = "data_parallel"
// CHECK-SAME: factor = 2
// CHECK-SAME: mesh_axis = "data"
// CHECK-SAME: arg = "g1"
// CHECK-SAME: class = "tensor_parallel"
// CHECK-SAME: factor = 4
// CHECK-SAME: mesh_axis = "model"
// CHECK-SAME: over_index = "N"

// The lowered tensors carry no shard layout — fabric-assign-layouts re-decides.
// CHECK: fabric.kernel @gemm(%0, %1) : (!fabric.dtensor<f32, [4, 4]>, !fabric.dtensor<f32, [4, 4]>)

"sdy.mesh"() <{mesh = #sdy.mesh<["data"=2, "model"=4]>, sym_name = "cluster"}> : () -> ()
"xern.kernel"() <{arg_shardings = [{device_set = "cluster", kind = "fsdp", mesh_dim = "data"},
                                   {device_set = "cluster", kind = "shard", mesh_dim = "model", over_index = "N"}],
                  sym_name = "sharded_matmul"}> ({
^entry(%a: !xern.tensor<[<"M", 4>, <"K", 4>], f32>,
       %b: !xern.tensor<[<"K", 4>, <"N", 4>], f32>):
  %c = "xern.contract"(%a, %b) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 4>, <"K", 4>], f32>,
         !xern.tensor<[<"K", 4>, <"N", 4>], f32>)
      -> !xern.tensor<[<"M", 4>, <"N", 4>], f32>
  "xern.return"(%c) : (!xern.tensor<[<"M", 4>, <"N", 4>], f32>) -> ()
}) : () -> ()
