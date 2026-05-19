// A 3-layer pre-norm transformer in Xern MLIR — the full-model
// milestone. Each layer is the p2_transformer block (attention
// sublayer + FFN sublayer, RMS-norm + residual); layer l's output
// feeds layer l+1. 36 ops -> a 36-rectangle Fabric
// program flowed through the generic graph composer onto the WSE.
"xern.kernel"() ({
^entry(%x: !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
       %g1_0: !xern.tensor<[#xern.index<"M", 16>], f32>,
       %Wq_0: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>,
       %Wk_0: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>,
       %Wv_0: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>,
       %Wo_0: !xern.tensor<[#xern.index<"D", 16>, #xern.index<"M", 16>], f32>,
       %g2_0: !xern.tensor<[#xern.index<"M", 16>], f32>,
       %W1_0: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"H", 32>], f32>,
       %W2_0: !xern.tensor<[#xern.index<"H", 32>, #xern.index<"M", 16>], f32>,
       %g1_1: !xern.tensor<[#xern.index<"M", 16>], f32>,
       %Wq_1: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>,
       %Wk_1: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>,
       %Wv_1: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>,
       %Wo_1: !xern.tensor<[#xern.index<"D", 16>, #xern.index<"M", 16>], f32>,
       %g2_1: !xern.tensor<[#xern.index<"M", 16>], f32>,
       %W1_1: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"H", 32>], f32>,
       %W2_1: !xern.tensor<[#xern.index<"H", 32>, #xern.index<"M", 16>], f32>,
       %g1_2: !xern.tensor<[#xern.index<"M", 16>], f32>,
       %Wq_2: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>,
       %Wk_2: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>,
       %Wv_2: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>,
       %Wo_2: !xern.tensor<[#xern.index<"D", 16>, #xern.index<"M", 16>], f32>,
       %g2_2: !xern.tensor<[#xern.index<"M", 16>], f32>,
       %W1_2: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"H", 32>], f32>,
       %W2_2: !xern.tensor<[#xern.index<"H", 32>, #xern.index<"M", 16>], f32>):
  // ---- layer 0 ----
  %nx_0 = "xern.rmsnorm"(%x, %g1_0)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>, !xern.tensor<[#xern.index<"M", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %Q_0 = "xern.contract"(%nx_0, %Wq_0) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>, !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %K_0 = "xern.contract"(%nx_0, %Wk_0) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>, !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %V_0 = "xern.contract"(%nx_0, %Wv_0) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>, !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %A_0 = "xern.attention"(%Q_0, %K_0, %V_0)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>, !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>, !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %O_0 = "xern.contract"(%A_0, %Wo_0) {contracted_indices = ["D"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>, !xern.tensor<[#xern.index<"D", 16>, #xern.index<"M", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %a_0 = "xern.add"(%x, %O_0)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>, !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %na_0 = "xern.rmsnorm"(%a_0, %g2_0)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>, !xern.tensor<[#xern.index<"M", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %h1_0 = "xern.contract"(%na_0, %W1_0) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>, !xern.tensor<[#xern.index<"M", 16>, #xern.index<"H", 32>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"H", 32>], f32>
  %h2_0 = "xern.gelu"(%h1_0)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"H", 32>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"H", 32>], f32>
  %h3_0 = "xern.contract"(%h2_0, %W2_0) {contracted_indices = ["H"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"H", 32>], f32>, !xern.tensor<[#xern.index<"H", 32>, #xern.index<"M", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %y_0 = "xern.add"(%a_0, %h3_0)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>, !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  // ---- layer 1 ----
  %nx_1 = "xern.rmsnorm"(%y_0, %g1_1)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>, !xern.tensor<[#xern.index<"M", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %Q_1 = "xern.contract"(%nx_1, %Wq_1) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>, !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %K_1 = "xern.contract"(%nx_1, %Wk_1) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>, !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %V_1 = "xern.contract"(%nx_1, %Wv_1) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>, !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %A_1 = "xern.attention"(%Q_1, %K_1, %V_1)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>, !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>, !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %O_1 = "xern.contract"(%A_1, %Wo_1) {contracted_indices = ["D"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>, !xern.tensor<[#xern.index<"D", 16>, #xern.index<"M", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %a_1 = "xern.add"(%y_0, %O_1)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>, !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %na_1 = "xern.rmsnorm"(%a_1, %g2_1)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>, !xern.tensor<[#xern.index<"M", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %h1_1 = "xern.contract"(%na_1, %W1_1) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>, !xern.tensor<[#xern.index<"M", 16>, #xern.index<"H", 32>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"H", 32>], f32>
  %h2_1 = "xern.gelu"(%h1_1)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"H", 32>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"H", 32>], f32>
  %h3_1 = "xern.contract"(%h2_1, %W2_1) {contracted_indices = ["H"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"H", 32>], f32>, !xern.tensor<[#xern.index<"H", 32>, #xern.index<"M", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %y_1 = "xern.add"(%a_1, %h3_1)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>, !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  // ---- layer 2 ----
  %nx_2 = "xern.rmsnorm"(%y_1, %g1_2)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>, !xern.tensor<[#xern.index<"M", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %Q_2 = "xern.contract"(%nx_2, %Wq_2) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>, !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %K_2 = "xern.contract"(%nx_2, %Wk_2) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>, !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %V_2 = "xern.contract"(%nx_2, %Wv_2) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>, !xern.tensor<[#xern.index<"M", 16>, #xern.index<"D", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %A_2 = "xern.attention"(%Q_2, %K_2, %V_2)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>, !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>, !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %O_2 = "xern.contract"(%A_2, %Wo_2) {contracted_indices = ["D"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>, !xern.tensor<[#xern.index<"D", 16>, #xern.index<"M", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %a_2 = "xern.add"(%y_1, %O_2)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>, !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %na_2 = "xern.rmsnorm"(%a_2, %g2_2)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>, !xern.tensor<[#xern.index<"M", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %h1_2 = "xern.contract"(%na_2, %W1_2) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>, !xern.tensor<[#xern.index<"M", 16>, #xern.index<"H", 32>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"H", 32>], f32>
  %h2_2 = "xern.gelu"(%h1_2)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"H", 32>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"H", 32>], f32>
  %h3_2 = "xern.contract"(%h2_2, %W2_2) {contracted_indices = ["H"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"H", 32>], f32>, !xern.tensor<[#xern.index<"H", 32>, #xern.index<"M", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  %y_2 = "xern.add"(%a_2, %h3_2)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>, !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>) -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>
  "xern.return"(%y_2)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>) -> ()
}) {sym_name = "full_model"} : () -> ()
