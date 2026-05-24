// CerebrasHLO P2 spatial-then-rmsnorm (DESIGN.md §17.5 slice 2d).
//
// A 2-op composed program where the spatial gemm feeds a downstream
// rms-norm via on-fabric routing. The rmsnorm consumer (pe_consumer_
// rmsnorm.csl) walks the snake-ordered slabs row-by-row to do the per-
// row sum-of-squares reduction, then scales by inv_rms * gamma.
"xern.kernel"() <{sym_name = "spatial_then_rmsnorm"}> ({
^entry(%A:     !xern.tensor<[<"M", 64>, <"K", 64>], f32>,
       %B:     !xern.tensor<[<"K", 64>, <"N", 64>], f32>,
       %gamma: !xern.tensor<[<"N", 64>], f32>):
  %C = "xern.contract"(%A, %B) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 64>, <"K", 64>], f32>,
         !xern.tensor<[<"K", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y = "xern.rmsnorm"(%C, %gamma)
      : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>,
         !xern.tensor<[<"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  "xern.return"(%Y) : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>) -> ()
}) : () -> ()
