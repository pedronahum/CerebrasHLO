// A full pre-norm transformer layer in Xern MLIR: an attention sublayer and
// an FFN sublayer, each with an RMS-norm and a residual add.
//   nx = rmsnorm(x);  Q,K,V = nx@Wq, nx@Wk, nx@Wv
//   a  = x + attention(Q,K,V)@Wo
//   na = rmsnorm(a);  h = gelu(na@W1)@W2
//   y  = a + h
// 12 ops -> a 12-rectangle Fabric program on a 4x3 PE grid. The RMS-norm
// fans out to 3 projection gemms and the attention joins them (3-in/3-out);
// x is shared by the first norm and the residual add. The emitter routes it
// to the generic graph composer.
"xern.kernel"() ({
^entry(%x:  !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
       %g1: !xern.tensor<[#xern.index<"M", 16>], f32>,
       %Wq: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>,
       %Wk: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>,
       %Wv: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>,
       %Wo: !xern.tensor<[#xern.index<"D", 16>, #xern.index<"M", 16>], f32>,
       %g2: !xern.tensor<[#xern.index<"M", 16>], f32>,
       %W1: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"H", 32>], f32>,
       %W2: !xern.tensor<[#xern.index<"H", 32>, #xern.index<"M", 16>], f32>):
  %nx = "xern.rmsnorm"(%x, %g1)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
         !xern.tensor<[#xern.index<"M", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %Q = "xern.contract"(%nx, %Wq) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
         !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %K = "xern.contract"(%nx, %Wk) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
         !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %V = "xern.contract"(%nx, %Wv) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
         !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %A = "xern.attention"(%Q, %K, %V)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %O = "xern.contract"(%A, %Wo) {contracted_indices = ["D"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>,
         !xern.tensor<[#xern.index<"D", 16>, #xern.index<"M", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %a = "xern.add"(%x, %O)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %na = "xern.rmsnorm"(%a, %g2)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
         !xern.tensor<[#xern.index<"M", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %h1 = "xern.contract"(%na, %W1) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
         !xern.tensor<[#xern.index<"M", 16>, #xern.index<"H", 32>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"H", 32>], f32>
  %h2 = "xern.gelu"(%h1)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"H", 32>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"H", 32>], f32>
  %h3 = "xern.contract"(%h2, %W2) {contracted_indices = ["H"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"H", 32>], f32>,
         !xern.tensor<[#xern.index<"H", 32>, #xern.index<"M", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %y = "xern.add"(%a, %h3)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  "xern.return"(%y)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>) -> ()
}) {sym_name = "transformer_layer"} : () -> ()
