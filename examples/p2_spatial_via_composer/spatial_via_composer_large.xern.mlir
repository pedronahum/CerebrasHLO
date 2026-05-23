// CerebrasHLO P2 spatial-via-composer at the auto-spatial ceiling (P=8).
// M=K=N=128 -> autoGemmGrid picks 8 (128/8 = 16 = kMinTile).
"xern.kernel"() <{sym_name = "spatial_large"}> ({
^entry(%A: !xern.tensor<[<"M", 128>, <"K", 128>], f32>,
       %B: !xern.tensor<[<"K", 128>, <"N", 128>], f32>):
  %C = "xern.contract"(%A, %B) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 128>, <"K", 128>], f32>,
         !xern.tensor<[<"K", 128>, <"N", 128>], f32>)
      -> !xern.tensor<[<"M", 128>, <"N", 128>], f32>
  "xern.return"(%C) : (!xern.tensor<[<"M", 128>, <"N", 128>], f32>) -> ()
}) : () -> ()
