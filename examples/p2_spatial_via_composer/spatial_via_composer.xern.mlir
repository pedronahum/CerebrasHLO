// CerebrasHLO P2 spatial-via-composer example (DESIGN.md §17.5 slice 2b.2).
//
// Same standalone matmul as examples/p3_gemm but routed end-to-end through
// the new composer path: slice 2a stamps `shard [P,P]` layout on the kernel
// I/O, which slice 2b's dispatch picks up to emit the sub-rect SUMMA
// template (8 files: layout + pe + filler + the vendor c2d fork) rather
// than the SDK-style 2-file kernel. P is auto-selected by `autoGemmGrid`;
// M=K=N=64 with `--gemm-grid=4` gives a 4x4 block.
"xern.kernel"() <{sym_name = "spatial_via_composer"}> ({
^entry(%A: !xern.tensor<[<"M", 64>, <"K", 64>], f32>,
       %B: !xern.tensor<[<"K", 64>, <"N", 64>], f32>):
  %C = "xern.contract"(%A, %B) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 64>, <"K", 64>], f32>,
         !xern.tensor<[<"K", 64>, <"N", 64>], f32>)
      -> !xern.tensor<[<"M", 64>, <"N", 64>], f32>
  "xern.return"(%C) : (!xern.tensor<[<"M", 64>, <"N", 64>], f32>) -> ()
}) : () -> ()
