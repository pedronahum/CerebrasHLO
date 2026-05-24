// CerebrasHLO chained gemm → gelu → gemm → add (slice 2b.3 chained
// coverage). Exercises the inter_out streaming path on pe_consumer_gelu.csl
// (= consumer kind 2, no host D operand).
//
//   Y2 = gelu(A1 @ B1) @ B2 + D2
//
// Forces gemm-grid=4 to get the spatial chained IR shape on M=K=N=16.
"xern.kernel"() <{sym_name = "chained_gelu"}> ({
^entry(%A1: !xern.tensor<[<"M", 16>, <"K", 16>], f32>,
       %B1: !xern.tensor<[<"K", 16>, <"N", 16>], f32>,
       %B2: !xern.tensor<[<"N", 16>, <"P", 16>], f32>,
       %D2: !xern.tensor<[<"M", 16>, <"P", 16>], f32>):
  %C1 = "xern.contract"(%A1, %B1) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 16>, <"K", 16>], f32>,
         !xern.tensor<[<"K", 16>, <"N", 16>], f32>)
      -> !xern.tensor<[<"M", 16>, <"N", 16>], f32>
  %Y1 = "xern.gelu"(%C1)
      : (!xern.tensor<[<"M", 16>, <"N", 16>], f32>)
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
