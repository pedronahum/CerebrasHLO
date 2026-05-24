// CerebrasHLO P2 spatial-then-add (DESIGN.md §17.5 slice 2d).
//
// A 2-op composed program where the spatial gemm feeds a downstream
// element-wise add via on-fabric routing. With slice 2d the slice-2a
// front-door IR (shard[P,P] gemm + program-level relayout + [1,1] add)
// auto-lowers through emitComposedSpatialAdd to the slice-2c.3 CSL:
// SUMMA on a [P,P] sub-block, post-SUMMA gather, route to an adjacent
// consumer cell, and an @add on the consumer — no host shuttle.
//
// Size note: M=K=N=48 with the per-PE-sized gather_buf (commit message
// "Right-size gather_buf per snake position …") lands gather_buf at
// (P*P-snake_pos)*Mt*Nt — 9 KiB at PE(Cb, Rb) for P=3 / Mt=Nt=16. Going
// to M=K=N=64 needs PE(Cb, Rb) to hold the full 16 KiB which currently
// overflows the WSE-3 .bss + .data.hi budget; the next increment is a
// streaming gather (forward each slab on the route as it arrives, never
// buffering the full M*N at PE-0).
"xern.kernel"() <{sym_name = "spatial_then_add"}> ({
^entry(%A: !xern.tensor<[<"M", 48>, <"K", 48>], f32>,
       %B: !xern.tensor<[<"K", 48>, <"N", 48>], f32>,
       %D: !xern.tensor<[<"M", 48>, <"N", 48>], f32>):
  %C = "xern.contract"(%A, %B) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 48>, <"K", 48>], f32>,
         !xern.tensor<[<"K", 48>, <"N", 48>], f32>)
      -> !xern.tensor<[<"M", 48>, <"N", 48>], f32>
  %Y = "xern.add"(%C, %D)
      : (!xern.tensor<[<"M", 48>, <"N", 48>], f32>,
         !xern.tensor<[<"M", 48>, <"N", 48>], f32>)
      -> !xern.tensor<[<"M", 48>, <"N", 48>], f32>
  "xern.return"(%Y) : (!xern.tensor<[<"M", 48>, <"N", 48>], f32>) -> ()
}) : () -> ()
