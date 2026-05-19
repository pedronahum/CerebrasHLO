// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// `xern.collective` folding. FSDP collectives — an all-gather of a sharded
// weight, a gradient all-reduce — are cross-system orchestration ops, the
// same SwarmX-level concern SDY ingestion drops for data-parallel sharding
// (DESIGN.md §10). CerebrasHLO compiles one wafer, where the tensor is
// already whole, so a shape-preserving collective is identity. The
// all-gathered weight folds away and the gemm consumes the graph input %W
// directly — no `fabric.kernel` for the collective.

// CHECK: fabric.program
// CHECK: fabric.dist "g0"
// CHECK: fabric.dist "g1"
// CHECK-NOT: collective
// CHECK: fabric.kernel @gemm(%0, %1) : (!fabric.dtensor<f32, [4, 4]>, !fabric.dtensor<f32, [4, 4]>)
// CHECK: fabric.collect "Y"
"xern.kernel"() <{sym_name = "row_parallel"}> ({
^entry(%A: !xern.tensor<[<"M", 4>, <"K", 4>], f32>,
       %W: !xern.tensor<[<"K", 4>, <"N", 4>], f32>):
  %Wg = "xern.collective"(%W) <{device_set = "cluster", kind = 1 : i32, reduce_op = ""}>
      {fsdp_all_gather = true, mesh_axis = "data"}
      : (!xern.tensor<[<"K", 4>, <"N", 4>], f32>)
      -> !xern.tensor<[<"K", 4>, <"N", 4>], f32>
  %C = "xern.contract"(%A, %Wg) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 4>, <"K", 4>], f32>,
         !xern.tensor<[<"K", 4>, <"N", 4>], f32>)
      -> !xern.tensor<[<"M", 4>, <"N", 4>], f32>
  "xern.return"(%C) : (!xern.tensor<[<"M", 4>, <"N", 4>], f32>) -> ()
}) : () -> ()
