// CerebrasHLO THREE transformer blocks stacked into ONE slice-3 dispatch.
//
// Each layer: prenorm-attn (with 1/sqrt(d)) + residual + prenorm-FFN + residual.
//
// Stage breakdown (1 leading prefix + 17 chained stages — exercises the
// 24-stage cap bump from 16):
//   pre:        g_pre1 leading rmsnorm on X
//   stages 0-4   : layer 1 (attn 2 stages + urmsnorm + FFN 2 stages)
//   stages 5-10  : urmsnorm + layer 2 (5 stages)
//   stages 11-16 : urmsnorm + layer 3 (5 stages)
"xern.kernel"() <{sym_name = "three_layer_block"}> ({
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
       %R4:   !xern.tensor<[<"T", 64>, <"D", 64>], bf16>,
       %Gp3:  !xern.tensor<[<"D", 64>], bf16>,
       %Wk3:  !xern.tensor<[<"D", 64>, <"S",  64>], bf16>,
       %Wv3:  !xern.tensor<[<"S", 64>, <"D",  64>], bf16>,
       %R5:   !xern.tensor<[<"T", 64>, <"D", 64>], bf16>,
       %Gm3:  !xern.tensor<[<"D", 64>], bf16>,
       %W13:  !xern.tensor<[<"D", 64>, <"H",  64>], bf16>,
       %W23:  !xern.tensor<[<"H", 64>, <"D",  64>], bf16>,
       %R6:   !xern.tensor<[<"T", 64>, <"D", 64>], bf16>):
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
  // ===== Layer 3 =====
  %XN3 = "xern.rmsnorm"(%F2, %Gp3) : (!xern.tensor<[<"T", 64>, <"D", 64>], bf16>, !xern.tensor<[<"D", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"D", 64>], bf16>
  %S3  = "xern.contract"(%XN3, %Wk3) <{contracted_indices = ["D"]}> : (!xern.tensor<[<"T", 64>, <"D", 64>], bf16>, !xern.tensor<[<"D", 64>, <"S", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"S", 64>], bf16>
  %P3  = "xern.reduce"(%S3) <{kind = 4 : i32, over_indices = ["S"], scale = 0.125 : f32}> : (!xern.tensor<[<"T", 64>, <"S", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"S", 64>], bf16>
  %Z3  = "xern.contract"(%P3, %Wv3) <{contracted_indices = ["S"]}> : (!xern.tensor<[<"T", 64>, <"S", 64>], bf16>, !xern.tensor<[<"S", 64>, <"D", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"D", 64>], bf16>
  %Y3  = "xern.add"(%Z3, %R5) : (!xern.tensor<[<"T", 64>, <"D", 64>], bf16>, !xern.tensor<[<"T", 64>, <"D", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"D", 64>], bf16>
  %N3  = "xern.rmsnorm"(%Y3, %Gm3) : (!xern.tensor<[<"T", 64>, <"D", 64>], bf16>, !xern.tensor<[<"D", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"D", 64>], bf16>
  %H3  = "xern.contract"(%N3, %W13) <{contracted_indices = ["D"]}> : (!xern.tensor<[<"T", 64>, <"D", 64>], bf16>, !xern.tensor<[<"D", 64>, <"H", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"H", 64>], bf16>
  %A3  = "xern.gelu"(%H3) : (!xern.tensor<[<"T", 64>, <"H", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"H", 64>], bf16>
  %O3  = "xern.contract"(%A3, %W23) <{contracted_indices = ["H"]}> : (!xern.tensor<[<"T", 64>, <"H", 64>], bf16>, !xern.tensor<[<"H", 64>, <"D", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"D", 64>], bf16>
  %F3  = "xern.add"(%O3, %R6) : (!xern.tensor<[<"T", 64>, <"D", 64>], bf16>, !xern.tensor<[<"T", 64>, <"D", 64>], bf16>) -> !xern.tensor<[<"T", 64>, <"D", 64>], bf16>
  "xern.return"(%F3) : (!xern.tensor<[<"T", 64>, <"D", 64>], bf16>) -> ()
}) : () -> ()
