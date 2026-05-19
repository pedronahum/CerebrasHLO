// RUN: cerebras-hlo-opt --xern-to-fabric --verify-diagnostics %s
//
// A fused xat attention whose BatchHeads leading dimension is > 1 is a typed
// error: unlike a contract, collapsing the batch into the rows would let
// attention mix sequences. The batched unroll is stage 1b.

"xern.kernel"() <{sym_name = "attn"}> ({
^entry(%Q: !xern.tensor<[<"BH", 2>, <"S", 4>, <"D", 4>], f32>,
       %K: !xern.tensor<[<"BH", 2>, <"KS", 4>, <"D", 4>], f32>,
       %V: !xern.tensor<[<"BH", 2>, <"KS", 4>, <"D", 4>], f32>):
  %qk = "xat.qk_contract"(%Q, %K) <{scale = 1.000000e+00 : f32}>
      : (!xern.tensor<[<"BH", 2>, <"S", 4>, <"D", 4>], f32>,
         !xern.tensor<[<"BH", 2>, <"KS", 4>, <"D", 4>], f32>)
      -> !xern.tensor<[<"BH", 2>, <"S", 4>, <"KS", 4>], f32>
  %sm = "xat.softmax_reduce"(%qk) <{axis = -1 : i64}>
      : (!xern.tensor<[<"BH", 2>, <"S", 4>, <"KS", 4>], f32>)
      -> !xern.tensor<[<"BH", 2>, <"S", 4>, <"KS", 4>], f32>
  // expected-error @+1 {{batched attention (leading dimension 2 > 1)}}
  %o = "xat.sv_contract"(%sm, %V)
      : (!xern.tensor<[<"BH", 2>, <"S", 4>, <"KS", 4>], f32>,
         !xern.tensor<[<"BH", 2>, <"KS", 4>, <"D", 4>], f32>)
      -> !xern.tensor<[<"BH", 2>, <"S", 4>, <"D", 4>], f32>
  "xern.return"(%o) : (!xern.tensor<[<"BH", 2>, <"S", 4>, <"D", 4>], f32>) -> ()
}) : () -> ()
