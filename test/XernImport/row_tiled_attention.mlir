// RUN: cerebras-hlo-opt --xern-to-fabric='row-tiles=4' --verify-diagnostics %s
//
// Row replication splits the leading dimension and runs each band
// independently — correct only for a row-wise graph. Attention couples rows
// (a query attends across the sequence), so `--row-tiles` on a graph that
// contains attention is a typed error rather than a silent miscompile.
"xern.kernel"() <{sym_name = "attn_mlp"}> ({
^entry(%Q: !xern.tensor<[<"S", 16>, <"D", 16>], f32>,
       %K: !xern.tensor<[<"S", 16>, <"D", 16>], f32>,
       %V: !xern.tensor<[<"S", 16>, <"D", 16>], f32>,
       %W: !xern.tensor<[<"D", 16>, <"D", 16>], f32>):
  // expected-error @+1 {{--row-tiles cannot row-replicate a graph containing attention}}
  %a = "xern.attention"(%Q, %K, %V)
      : (!xern.tensor<[<"S", 16>, <"D", 16>], f32>,
         !xern.tensor<[<"S", 16>, <"D", 16>], f32>,
         !xern.tensor<[<"S", 16>, <"D", 16>], f32>)
      -> !xern.tensor<[<"S", 16>, <"D", 16>], f32>
  %y = "xern.contract"(%a, %W) <{contracted_indices = ["D"]}>
      : (!xern.tensor<[<"S", 16>, <"D", 16>], f32>,
         !xern.tensor<[<"D", 16>, <"D", 16>], f32>)
      -> !xern.tensor<[<"S", 16>, <"D", 16>], f32>
  "xern.return"(%y) : (!xern.tensor<[<"S", 16>, <"D", 16>], f32>) -> ()
}) : () -> ()
