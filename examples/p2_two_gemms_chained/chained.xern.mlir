// CerebrasHLO P2 chained spatial gemms (DESIGN.md §17.5 slice 2b.3 chained).
//
// Y2 = (A1 @ B1 + D1) @ B2 + D2 — the transformer FFN unlock at IR level.
// Block 1's gemm output feeds block 2's gemm input via consumer 1's add;
// the slice-2b.3 chained emitter packs this into two PxP SUMMA sub-blocks
// stacked vertically with an on-fabric inter-block route.
"xern.kernel"() <{sym_name = "chained_gemms"}> ({
^entry(%A1: !xern.tensor<[<"M", 16>, <"K", 16>], f32>,
       %B1: !xern.tensor<[<"K", 16>, <"N", 16>], f32>,
       %D1: !xern.tensor<[<"M", 16>, <"N", 16>], f32>,
       %B2: !xern.tensor<[<"N", 16>, <"P", 16>], f32>,
       %D2: !xern.tensor<[<"M", 16>, <"P", 16>], f32>):
  %C1 = "xern.contract"(%A1, %B1) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 16>, <"K", 16>], f32>,
         !xern.tensor<[<"K", 16>, <"N", 16>], f32>)
      -> !xern.tensor<[<"M", 16>, <"N", 16>], f32>
  %Y1 = "xern.add"(%C1, %D1)
      : (!xern.tensor<[<"M", 16>, <"N", 16>], f32>,
         !xern.tensor<[<"M", 16>, <"N", 16>], f32>)
      -> !xern.tensor<[<"M", 16>, <"N", 16>], f32>
  %C2 = "xern.contract"(%Y1, %B2) <{contracted_indices = ["N"]}>
      : (!xern.tensor<[<"M", 16>, <"N", 16>], f32>,
         !xern.tensor<[<"N", 16>, <"P", 16>], f32>)
      -> !xern.tensor<[<"M", 16>, <"P", 16>], f32>
  %Y2 = "xern.add"(%C2, %D2)
      : (!xern.tensor<[<"M", 16>, <"P", 16>], f32>,
         !xern.tensor<[<"M", 16>, <"P", 16>], f32>)
      -> !xern.tensor<[<"M", 16>, <"P", 16>], f32>
  "xern.return"(%Y2) : (!xern.tensor<[<"M", 16>, <"P", 16>], f32>) -> ()
}) : () -> ()
