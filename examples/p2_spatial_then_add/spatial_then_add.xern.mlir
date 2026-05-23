// CerebrasHLO P2 spatial-then-add (DESIGN.md §17.5 slice 2d).
//
// A 2-op composed program where the spatial gemm feeds a downstream
// element-wise add via on-fabric routing. With slice 2d the slice-2a
// front-door IR (shard[P,P] gemm + program-level relayout + [1,1] add)
// auto-lowers through emitComposedSpatialAdd to the slice-2c.3 CSL:
// SUMMA on a [P,P] sub-block, post-SUMMA gather, route to an adjacent
// consumer cell, and an @add on the consumer — no host shuttle.
"xern.kernel"() <{sym_name = "spatial_then_add"}> ({
^entry(%A: !xern.tensor<[<"M", 32>, <"K", 32>], f32>,
       %B: !xern.tensor<[<"K", 32>, <"N", 32>], f32>,
       %D: !xern.tensor<[<"M", 32>, <"N", 32>], f32>):
  %C = "xern.contract"(%A, %B) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 32>, <"K", 32>], f32>,
         !xern.tensor<[<"K", 32>, <"N", 32>], f32>)
      -> !xern.tensor<[<"M", 32>, <"N", 32>], f32>
  %Y = "xern.add"(%C, %D)
      : (!xern.tensor<[<"M", 32>, <"N", 32>], f32>,
         !xern.tensor<[<"M", 32>, <"N", 32>], f32>)
      -> !xern.tensor<[<"M", 32>, <"N", 32>], f32>
  "xern.return"(%Y) : (!xern.tensor<[<"M", 32>, <"N", 32>], f32>) -> ()
}) : () -> ()
