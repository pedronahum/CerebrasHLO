// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// `xat.groupnorm_reduce(input, gamma, beta) {num_groups, epsilon}`
// decomposes into a long chain — reshape `[..., C] -> [M*G, C/G]`,
// reduce(mean) + broadcast + sub for centring, mul-square + reduce(mean)
// for variance, eps add + rsqrt + broadcast + mul for normalising,
// reshape back, then per-channel gamma/beta broadcasts. The original
// xat op disappears.

// CHECK: fabric.program dims
// CHECK-NOT: groupnorm_reduce
// CHECK-DAG: fabric.kernel @reshape
// CHECK-DAG: fabric.kernel @reduce
// CHECK-DAG: fabric.kernel @sub
// CHECK-DAG: fabric.kernel @add
// CHECK-DAG: fabric.kernel @mul
// CHECK-DAG: fabric.kernel @broadcast
// CHECK-DAG: fabric.collect "Y"
"xern.kernel"() ({
^entry(%X: !xern.tensor<[#xern.index<"M", 8>, #xern.index<"C", 16>], f32>,
       %g: !xern.tensor<[#xern.index<"C", 16>], f32>,
       %b: !xern.tensor<[#xern.index<"C", 16>], f32>):
  %y = "xat.groupnorm_reduce"(%X, %g, %b)
      {num_groups = 4 : i32, epsilon = 1.0e-5 : f32}
      : (!xern.tensor<[#xern.index<"M", 8>, #xern.index<"C", 16>], f32>,
         !xern.tensor<[#xern.index<"C", 16>], f32>,
         !xern.tensor<[#xern.index<"C", 16>], f32>)
      -> !xern.tensor<[#xern.index<"M", 8>, #xern.index<"C", 16>], f32>
  "xern.return"(%y)
      : (!xern.tensor<[#xern.index<"M", 8>, #xern.index<"C", 16>], f32>) -> ()
}) {sym_name = "gn"} : () -> ()
