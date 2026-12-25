// Deep chain — 12 gemm+add stages — exercises the 16-slot post_op /
// stage_kind capacity (>= bumped from 8). MVP test for chains > 8.
"xern.kernel"() <{sym_name = "deep_chain"}> ({
^entry(%A:  !xern.tensor<[<"M", 64>, <"K", 64>], f32>,
       %B0: !xern.tensor<[<"K", 64>, <"N", 64>], f32>,
       %D0: !xern.tensor<[<"M", 64>, <"N", 64>], f32>,
       %B1: !xern.tensor<[<"N", 64>, <"N", 64>], f32>,
       %D1: !xern.tensor<[<"M", 64>, <"N", 64>], f32>,
       %B2: !xern.tensor<[<"N", 64>, <"N", 64>], f32>,
       %D2: !xern.tensor<[<"M", 64>, <"N", 64>], f32>,
       %B3: !xern.tensor<[<"N", 64>, <"N", 64>], f32>,
       %D3: !xern.tensor<[<"M", 64>, <"N", 64>], f32>,
       %B4: !xern.tensor<[<"N", 64>, <"N", 64>], f32>,
       %D4: !xern.tensor<[<"M", 64>, <"N", 64>], f32>,
       %B5: !xern.tensor<[<"N", 64>, <"N", 64>], f32>,
       %D5: !xern.tensor<[<"M", 64>, <"N", 64>], f32>,
       %B6: !xern.tensor<[<"N", 64>, <"N", 64>], f32>,
       %D6: !xern.tensor<[<"M", 64>, <"N", 64>], f32>,
       %B7: !xern.tensor<[<"N", 64>, <"N", 64>], f32>,
       %D7: !xern.tensor<[<"M", 64>, <"N", 64>], f32>,
       %B8: !xern.tensor<[<"N", 64>, <"N", 64>], f32>,
       %D8: !xern.tensor<[<"M", 64>, <"N", 64>], f32>,
       %B9: !xern.tensor<[<"N", 64>, <"N", 64>], f32>,
       %D9: !xern.tensor<[<"M", 64>, <"N", 64>], f32>,
       %B10: !xern.tensor<[<"N", 64>, <"N", 64>], f32>,
       %D10: !xern.tensor<[<"M", 64>, <"N", 64>], f32>,
       %B11: !xern.tensor<[<"N", 64>, <"N", 64>], f32>,
       %D11: !xern.tensor<[<"M", 64>, <"N", 64>], f32>):
  %C0  = "xern.contract"(%A, %B0)  <{contracted_indices = ["K"]}> : (!xern.tensor<[<"M", 64>, <"K", 64>], f32>, !xern.tensor<[<"K", 64>, <"N", 64>], f32>) -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y0  = "xern.add"(%C0,  %D0)  : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>, !xern.tensor<[<"M", 64>, <"N", 64>], f32>) -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %C1  = "xern.contract"(%Y0, %B1)  <{contracted_indices = ["N"]}> : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>, !xern.tensor<[<"N", 64>, <"N", 64>], f32>) -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y1  = "xern.add"(%C1,  %D1)  : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>, !xern.tensor<[<"M", 64>, <"N", 64>], f32>) -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %C2  = "xern.contract"(%Y1, %B2)  <{contracted_indices = ["N"]}> : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>, !xern.tensor<[<"N", 64>, <"N", 64>], f32>) -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y2  = "xern.add"(%C2,  %D2)  : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>, !xern.tensor<[<"M", 64>, <"N", 64>], f32>) -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %C3  = "xern.contract"(%Y2, %B3)  <{contracted_indices = ["N"]}> : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>, !xern.tensor<[<"N", 64>, <"N", 64>], f32>) -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y3  = "xern.add"(%C3,  %D3)  : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>, !xern.tensor<[<"M", 64>, <"N", 64>], f32>) -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %C4  = "xern.contract"(%Y3, %B4)  <{contracted_indices = ["N"]}> : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>, !xern.tensor<[<"N", 64>, <"N", 64>], f32>) -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y4  = "xern.add"(%C4,  %D4)  : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>, !xern.tensor<[<"M", 64>, <"N", 64>], f32>) -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %C5  = "xern.contract"(%Y4, %B5)  <{contracted_indices = ["N"]}> : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>, !xern.tensor<[<"N", 64>, <"N", 64>], f32>) -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y5  = "xern.add"(%C5,  %D5)  : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>, !xern.tensor<[<"M", 64>, <"N", 64>], f32>) -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %C6  = "xern.contract"(%Y5, %B6)  <{contracted_indices = ["N"]}> : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>, !xern.tensor<[<"N", 64>, <"N", 64>], f32>) -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y6  = "xern.add"(%C6,  %D6)  : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>, !xern.tensor<[<"M", 64>, <"N", 64>], f32>) -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %C7  = "xern.contract"(%Y6, %B7)  <{contracted_indices = ["N"]}> : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>, !xern.tensor<[<"N", 64>, <"N", 64>], f32>) -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y7  = "xern.add"(%C7,  %D7)  : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>, !xern.tensor<[<"M", 64>, <"N", 64>], f32>) -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %C8  = "xern.contract"(%Y7, %B8)  <{contracted_indices = ["N"]}> : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>, !xern.tensor<[<"N", 64>, <"N", 64>], f32>) -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y8  = "xern.add"(%C8,  %D8)  : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>, !xern.tensor<[<"M", 64>, <"N", 64>], f32>) -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %C9  = "xern.contract"(%Y8, %B9)  <{contracted_indices = ["N"]}> : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>, !xern.tensor<[<"N", 64>, <"N", 64>], f32>) -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y9  = "xern.add"(%C9,  %D9)  : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>, !xern.tensor<[<"M", 64>, <"N", 64>], f32>) -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %C10 = "xern.contract"(%Y9, %B10) <{contracted_indices = ["N"]}> : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>, !xern.tensor<[<"N", 64>, <"N", 64>], f32>) -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y10 = "xern.add"(%C10, %D10) : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>, !xern.tensor<[<"M", 64>, <"N", 64>], f32>) -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %C11 = "xern.contract"(%Y10, %B11) <{contracted_indices = ["N"]}> : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>, !xern.tensor<[<"N", 64>, <"N", 64>], f32>) -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  %Y11 = "xern.add"(%C11, %D11) : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>, !xern.tensor<[<"M", 64>, <"N", 64>], f32>) -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  "xern.return"(%Y11) : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>) -> ()
}) : () -> ()
