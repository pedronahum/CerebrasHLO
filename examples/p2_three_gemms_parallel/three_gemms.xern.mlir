// CerebrasHLO P2 three-gemms-in-parallel (DESIGN.md §17.5 slice 2b.3, K=3).
// Three independent (gemm, add) chains. Demonstrates the K-generalised
// multi-block placer — the emitter detects 6 rects + 3 relayouts and the
// new layout_multi.csl walks place_block once per chain.
"xern.kernel"() <{sym_name = "three_gemms"}> ({
^entry(%A0: !xern.tensor<[<"M", 64>, <"K", 64>], f32>,
       %B0: !xern.tensor<[<"K", 64>, <"N", 64>], f32>,
       %D0: !xern.tensor<[<"M", 64>, <"N", 64>], f32>,
       %A1: !xern.tensor<[<"M", 64>, <"K", 64>], f32>,
       %B1: !xern.tensor<[<"K", 64>, <"N", 64>], f32>,
       %D1: !xern.tensor<[<"M", 64>, <"N", 64>], f32>,
       %A2: !xern.tensor<[<"M", 64>, <"K", 64>], f32>,
       %B2: !xern.tensor<[<"K", 64>, <"N", 64>], f32>,
       %D2: !xern.tensor<[<"M", 64>, <"N", 64>], f32>):
  %C0 = "xern.contract"(%A0, %B0) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 64>, <"K", 64>], f32>,
         !xern.tensor<[<"K", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y0 = "xern.add"(%C0, %D0)
      : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>,
         !xern.tensor<[<"M", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %C1 = "xern.contract"(%A1, %B1) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 64>, <"K", 64>], f32>,
         !xern.tensor<[<"K", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y1 = "xern.add"(%C1, %D1)
      : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>,
         !xern.tensor<[<"M", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %C2 = "xern.contract"(%A2, %B2) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 64>, <"K", 64>], f32>,
         !xern.tensor<[<"K", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y2 = "xern.add"(%C2, %D2)
      : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>,
         !xern.tensor<[<"M", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  "xern.return"(%Y2) : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>) -> ()
}) : () -> ()
