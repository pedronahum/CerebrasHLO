// CerebrasHLO chained gemms at M=K=N=64 (slice 2b.3 chained scale-up,
// task #27). The Mt=Kt=Nt=16 per-PE tile matches the slice-2d M=64 path —
// the per-PE streaming budget (gather_buf = 1 slab) already fits the
// chained kernel's worst-case 2× M*N consumer buffer at M=64 P=4.
//
//   Y2 = (A1 @ B1 + D1) @ B2 + D2   at M=K=N=64
"xern.kernel"() <{sym_name = "chained_64"}> ({
^entry(%A1: !xern.tensor<[<"M", 64>, <"K", 64>], f32>,
       %B1: !xern.tensor<[<"K", 64>, <"N", 64>], f32>,
       %D1: !xern.tensor<[<"M", 64>, <"N", 64>], f32>,
       %B2: !xern.tensor<[<"N", 64>, <"P", 64>], f32>,
       %D2: !xern.tensor<[<"M", 64>, <"P", 64>], f32>):
  %C1 = "xern.contract"(%A1, %B1) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 64>, <"K", 64>], f32>,
         !xern.tensor<[<"K", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y1 = "xern.add"(%C1, %D1)
      : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>,
         !xern.tensor<[<"M", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %C2 = "xern.contract"(%Y1, %B2) <{contracted_indices = ["N"]}>
      : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>,
         !xern.tensor<[<"N", 64>, <"P", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"P", 64>], f32>
  %Y2 = "xern.add"(%C2, %D2)
      : (!xern.tensor<[<"M", 64>, <"P", 64>], f32>,
         !xern.tensor<[<"M", 64>, <"P", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"P", 64>], f32>
  "xern.return"(%Y2) : (!xern.tensor<[<"M", 64>, <"P", 64>], f32>) -> ()
}) : () -> ()
