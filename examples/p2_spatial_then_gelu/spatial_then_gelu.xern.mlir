// CerebrasHLO P2 spatial-then-gelu (DESIGN.md §17.5 slice 2d).
//
// A 2-op composed program where the spatial gemm feeds a downstream
// element-wise gelu via on-fabric routing — the FFN's hidden layer.
// The slice-2a front-door IR (shard[P,P] gemm + program-level relayout
// + [1,1] gelu) auto-lowers through emitComposedSpatial2Op to the
// slice-2c CSL with consumer_kind=2 → pe_consumer_gelu.csl.
"xern.kernel"() <{sym_name = "spatial_then_gelu"}> ({
^entry(%A: !xern.tensor<[<"M", 64>, <"K", 64>], f32>,
       %B: !xern.tensor<[<"K", 64>, <"N", 64>], f32>):
  %C = "xern.contract"(%A, %B) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 64>, <"K", 64>], f32>,
         !xern.tensor<[<"K", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y = "xern.gelu"(%C)
      : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  "xern.return"(%Y) : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>) -> ()
}) : () -> ()
