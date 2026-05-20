// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// `xat.rms_reduce` has the same semantics as `xern.rmsnorm` —
// `x * rsqrt(mean(x^2) + eps) * weight` — and routes to the @rmsnorm
// kernel directly, carrying its `epsilon` as the kernel's `eps` attr.

// CHECK: fabric.program dims
// CHECK: fabric.kernel @rmsnorm({{.*}}) {eps = 9.99999997E-7 : f32}
// CHECK: fabric.kernel @add
// CHECK: fabric.collect "Y"
"xern.kernel"() ({
^entry(%X: !xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>,
       %g: !xern.tensor<[#xern.index<"D", 8>], f32>):
  %N = "xat.rms_reduce"(%X, %g) {epsilon = 1.0e-6 : f32}
      : (!xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>,
         !xern.tensor<[#xern.index<"D", 8>], f32>)
      -> !xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>
  %Y = "xern.add"(%N, %X)
      : (!xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>,
         !xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>)
      -> !xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>
  "xern.return"(%Y)
      : (!xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>) -> ()
}) {sym_name = "rms"} : () -> ()
