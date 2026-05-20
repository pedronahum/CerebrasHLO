// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// `xat.fused_qks` (the QK^T + softmax fusion) and `xat.fused_rms_scale`
// (RMS norm + per-feature scale) take new kernels.

// CHECK: fabric.program dims
// CHECK-DAG: fabric.kernel @qks({{.*}}) {scale = 3.535000e-01 : f32}
// CHECK-DAG: fabric.kernel @rms_scale
// CHECK-DAG: fabric.collect "Y"
"xern.kernel"() ({
^entry(%Q: !xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>,
       %K: !xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>,
       %X: !xern.tensor<[#xern.index<"R", 8>, #xern.index<"D", 8>], f32>,
       %W: !xern.tensor<[#xern.index<"D", 8>], f32>,
       %S: !xern.tensor<[#xern.index<"D", 8>], f32>):
  %A = "xat.fused_qks"(%Q, %K) {scale = 0.3535 : f32, softmax_axis = 1 : i64}
      : (!xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>,
         !xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>)
      -> !xern.tensor<[#xern.index<"T", 8>, #xern.index<"T2", 8>], f32>
  %N = "xat.fused_rms_scale"(%X, %W, %S) {epsilon = 1.0e-6 : f32}
      : (!xern.tensor<[#xern.index<"R", 8>, #xern.index<"D", 8>], f32>,
         !xern.tensor<[#xern.index<"D", 8>], f32>,
         !xern.tensor<[#xern.index<"D", 8>], f32>)
      -> !xern.tensor<[#xern.index<"R", 8>, #xern.index<"D", 8>], f32>
  %Y = "xern.add"(%N, %X)
      : (!xern.tensor<[#xern.index<"R", 8>, #xern.index<"D", 8>], f32>,
         !xern.tensor<[#xern.index<"R", 8>, #xern.index<"D", 8>], f32>)
      -> !xern.tensor<[#xern.index<"R", 8>, #xern.index<"D", 8>], f32>
  "xern.return"(%Y)
      : (!xern.tensor<[#xern.index<"R", 8>, #xern.index<"D", 8>], f32>) -> ()
}) {sym_name = "qks_rms_scale"} : () -> ()
