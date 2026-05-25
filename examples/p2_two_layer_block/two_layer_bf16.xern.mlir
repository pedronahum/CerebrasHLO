// CerebrasHLO TWO transformer blocks stacked into ONE slice-3 dispatch
// (DESIGN.md §17.5 slice 3 + mid-chain unary + 16-stage cap).
//
// Layer 1: prenorm-attn (with 1/sqrt(d) scale) + residual + prenorm-FFN + residual
// Layer 2: prenorm-attn (with 1/sqrt(d) scale) + residual + prenorm-FFN + residual
//
// Stage breakdown (1 leading prefix + 11 chained stages):
//   pre:      g_pre1 leading rmsnorm on X
//   stage 0  : gemm Q1@K1  + softmax(*1/√d)
//   stage 1  : gemm @V1    + add R1               (layer-1 attn residual)
//   stage 2* : urmsnorm(g_mid1)                   (between attn & FFN, layer 1)
//   stage 3  : gemm W1_1   + gelu
//   stage 4  : gemm W2_1   + add R2               (layer-1 FFN residual)
//   stage 5* : urmsnorm(g_pre2)                   (pre-norm for layer 2)
//   stage 6  : gemm Q2@K2  + softmax(*1/√d)
//   stage 7  : gemm @V2    + add R3               (layer-2 attn residual)
//   stage 8* : urmsnorm(g_mid2)                   (between attn & FFN, layer 2)
//   stage 9  : gemm W1_2   + gelu
//   stage 10 : gemm W2_2   + add R4               (layer-2 FFN residual)
//
// (* unary stage — no SUMMA, runs in place on C_tile.)
"xern.kernel"() <{sym_name = "two_layer_block"}> ({
^entry(%X:    !xern.tensor<[<"T", 64>, <"D", 64>], bf16>,
       %Gp1:  !xern.tensor<[<"D", 64>], bf16>,
       %Wk1:  !xern.tensor<[<"D", 64>, <"S",  64>], bf16>,
       %Wv1:  !xern.tensor<[<"S", 64>, <"D",  64>], bf16>,
       %R1:   !xern.tensor<[<"T", 64>, <"D", 64>], bf16>,
       %Gm1:  !xern.tensor<[<"D", 64>], bf16>,
       %W11:  !xern.tensor<[<"D", 64>, <"H",  64>], bf16>,
       %W21:  !xern.tensor<[<"H", 64>, <"D",  64>], bf16>,
       %R2:   !xern.tensor<[<"T", 64>, <"D", 64>], bf16>,
       %Gp2:  !xern.tensor<[<"D", 64>], bf16>,
       %Wk2:  !xern.tensor<[<"D", 64>, <"S",  64>], bf16>,
       %Wv2:  !xern.tensor<[<"S", 64>, <"D",  64>], bf16>,
       %R3:   !xern.tensor<[<"T", 64>, <"D", 64>], bf16>,
       %Gm2:  !xern.tensor<[<"D", 64>], bf16>,
       %W12:  !xern.tensor<[<"D", 64>, <"H",  64>], bf16>,
       %W22:  !xern.tensor<[<"H", 64>, <"D",  64>], bf16>,
       %R4:   !xern.tensor<[<"T", 64>, <"D", 64>], bf16>):
  // ===== Layer 1 =====
  %XN1 = "xern.rmsnorm"(%X, %Gp1) : (!xern.tensor<[<"T", 64>, <"D", 64>], bf16>, !xern.tensor<[<"D", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"D", 64>], bf16>
  %S1  = "xern.contract"(%XN1, %Wk1) <{contracted_indices = ["D"]}> : (!xern.tensor<[<"T", 64>, <"D", 64>], bf16>, !xern.tensor<[<"D", 64>, <"S", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"S", 64>], bf16>
  %P1  = "xern.reduce"(%S1) <{kind = 4 : i32, over_indices = ["S"], scale = 0.125 : f32}> : (!xern.tensor<[<"T", 64>, <"S", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"S", 64>], bf16>
  %Z1  = "xern.contract"(%P1, %Wv1) <{contracted_indices = ["S"]}> : (!xern.tensor<[<"T", 64>, <"S", 64>], bf16>, !xern.tensor<[<"S", 64>, <"D", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"D", 64>], bf16>
  %Y1  = "xern.add"(%Z1, %R1) : (!xern.tensor<[<"T", 64>, <"D", 64>], bf16>, !xern.tensor<[<"T", 64>, <"D", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"D", 64>], bf16>
  %N1  = "xern.rmsnorm"(%Y1, %Gm1) : (!xern.tensor<[<"T", 64>, <"D", 64>], bf16>, !xern.tensor<[<"D", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"D", 64>], bf16>
  %H1  = "xern.contract"(%N1, %W11) <{contracted_indices = ["D"]}> : (!xern.tensor<[<"T", 64>, <"D", 64>], bf16>, !xern.tensor<[<"D", 64>, <"H", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"H", 64>], bf16>
  %A1  = "xern.gelu"(%H1) : (!xern.tensor<[<"T", 64>, <"H", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"H", 64>], bf16>
  %O1  = "xern.contract"(%A1, %W21) <{contracted_indices = ["H"]}> : (!xern.tensor<[<"T", 64>, <"H", 64>], bf16>, !xern.tensor<[<"H", 64>, <"D", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"D", 64>], bf16>
  %F1  = "xern.add"(%O1, %R2) : (!xern.tensor<[<"T", 64>, <"D", 64>], bf16>, !xern.tensor<[<"T", 64>, <"D", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"D", 64>], bf16>
  // ===== Layer 2 =====
  %XN2 = "xern.rmsnorm"(%F1, %Gp2) : (!xern.tensor<[<"T", 64>, <"D", 64>], bf16>, !xern.tensor<[<"D", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"D", 64>], bf16>
  %S2  = "xern.contract"(%XN2, %Wk2) <{contracted_indices = ["D"]}> : (!xern.tensor<[<"T", 64>, <"D", 64>], bf16>, !xern.tensor<[<"D", 64>, <"S", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"S", 64>], bf16>
  %P2  = "xern.reduce"(%S2) <{kind = 4 : i32, over_indices = ["S"], scale = 0.125 : f32}> : (!xern.tensor<[<"T", 64>, <"S", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"S", 64>], bf16>
  %Z2  = "xern.contract"(%P2, %Wv2) <{contracted_indices = ["S"]}> : (!xern.tensor<[<"T", 64>, <"S", 64>], bf16>, !xern.tensor<[<"S", 64>, <"D", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"D", 64>], bf16>
  %Y2  = "xern.add"(%Z2, %R3) : (!xern.tensor<[<"T", 64>, <"D", 64>], bf16>, !xern.tensor<[<"T", 64>, <"D", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"D", 64>], bf16>
  %N2  = "xern.rmsnorm"(%Y2, %Gm2) : (!xern.tensor<[<"T", 64>, <"D", 64>], bf16>, !xern.tensor<[<"D", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"D", 64>], bf16>
  %H2  = "xern.contract"(%N2, %W12) <{contracted_indices = ["D"]}> : (!xern.tensor<[<"T", 64>, <"D", 64>], bf16>, !xern.tensor<[<"D", 64>, <"H", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"H", 64>], bf16>
  %A2  = "xern.gelu"(%H2) : (!xern.tensor<[<"T", 64>, <"H", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"H", 64>], bf16>
  %O2  = "xern.contract"(%A2, %W22) <{contracted_indices = ["H"]}> : (!xern.tensor<[<"T", 64>, <"H", 64>], bf16>, !xern.tensor<[<"H", 64>, <"D", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"D", 64>], bf16>
  %F2  = "xern.add"(%O2, %R4) : (!xern.tensor<[<"T", 64>, <"D", 64>], bf16>, !xern.tensor<[<"T", 64>, <"D", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"D", 64>], bf16>
  "xern.return"(%F2) : (!xern.tensor<[<"T", 64>, <"D", 64>], bf16>) -> ()
}) : () -> ()
