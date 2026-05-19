// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// The P2 front door for `xern.slice` and `xern.concatenate`: a fused-QKV
// projection sliced into Q/K and re-joined. @slice carries its collapsed
// strided window; @concat its join axis. QKV fans out to the two slices.

// CHECK: fabric.program dims
// CHECK-DAG: fabric.kernel @gemm
// CHECK-DAG: fabric.kernel @slice({{.*}}) {slice_window = array<i64: 0, 1, 0, 1, 48>}
// CHECK-DAG: fabric.kernel @slice({{.*}}) {slice_window = array<i64: 0, 1, 16, 1, 48>}
// CHECK-DAG: fabric.kernel @add
// CHECK-DAG: fabric.kernel @concat({{.*}}) {concat_axis = 1 : i64}
// CHECK-DAG: fabric.collect "Y"
"xern.kernel"() ({
^entry(%X:    !xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
       %Wqkv: !xern.tensor<[#xern.index<"M", 16>, #xern.index<"F", 48>], f32>):
  %QKV = "xern.contract"(%X, %Wqkv) {contracted_indices = ["M"]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"M", 16>], f32>,
         !xern.tensor<[#xern.index<"M", 16>, #xern.index<"F", 48>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"F", 48>], f32>
  %Q = "xern.slice"(%QKV)
      {start_indices = [0, 0], limit_indices = [16, 16], strides = [1, 1]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"F", 48>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %K = "xern.slice"(%QKV)
      {start_indices = [0, 16], limit_indices = [16, 32], strides = [1, 1]}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"F", 48>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %G = "xern.elementwise"(%Q, %K) {op_kind = "add"}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>
  %Y = "xern.concatenate"(%G, %K) {dimension = 1 : i64}
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>,
         !xern.tensor<[#xern.index<"T", 16>, #xern.index<"D", 16>], f32>)
      -> !xern.tensor<[#xern.index<"T", 16>, #xern.index<"P", 32>], f32>
  "xern.return"(%Y)
      : (!xern.tensor<[#xern.index<"T", 16>, #xern.index<"P", 32>], f32>) -> ()
}) {sym_name = "qkv_split"} : () -> ()
