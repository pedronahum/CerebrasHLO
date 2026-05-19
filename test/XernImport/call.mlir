// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// `xern.call` inlining. A call-structured program — a composite kernel
// calling primitive kernels — flattens to one graph of primitive ops: each
// callee body is spliced in at the call site. The `main` driver kernel
// (argument-less, host constants + one call) is unwrapped to the compute
// kernel it calls; here `two_layer`, whose two `xern.call @linear` ops inline
// to two `@gemm` rectangles threaded producer-to-consumer.

// CHECK: fabric.program
// CHECK: fabric.dist "g0"
// CHECK: fabric.kernel @gemm
// CHECK: fabric.kernel @gemm
// CHECK-NOT: xern.call
// CHECK: fabric.collect "Y"

"xern.kernel"() <{sym_name = "linear"}> ({
^entry(%X: !xern.tensor<[<"M", 4>, <"K", 4>], f32>,
       %W: !xern.tensor<[<"K", 4>, <"M", 4>], f32>):
  %c = "xern.contract"(%X, %W) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 4>, <"K", 4>], f32>,
         !xern.tensor<[<"K", 4>, <"M", 4>], f32>)
      -> !xern.tensor<[<"M", 4>, <"M", 4>], f32>
  "xern.return"(%c) : (!xern.tensor<[<"M", 4>, <"M", 4>], f32>) -> ()
}) : () -> ()

"xern.kernel"() <{sym_name = "two_layer"}> ({
^entry(%X: !xern.tensor<[<"M", 4>, <"K", 4>], f32>,
       %W1: !xern.tensor<[<"K", 4>, <"M", 4>], f32>,
       %W2: !xern.tensor<[<"K", 4>, <"M", 4>], f32>):
  %h = "xern.call"(%X, %W1) <{callee = @linear}>
      : (!xern.tensor<[<"M", 4>, <"K", 4>], f32>,
         !xern.tensor<[<"K", 4>, <"M", 4>], f32>)
      -> !xern.tensor<[<"M", 4>, <"M", 4>], f32>
  %y = "xern.call"(%h, %W2) <{callee = @linear}>
      : (!xern.tensor<[<"M", 4>, <"M", 4>], f32>,
         !xern.tensor<[<"K", 4>, <"M", 4>], f32>)
      -> !xern.tensor<[<"M", 4>, <"M", 4>], f32>
  "xern.return"(%y) : (!xern.tensor<[<"M", 4>, <"M", 4>], f32>) -> ()
}) : () -> ()

"xern.kernel"() <{sym_name = "main"}> ({
  %0 = "xern.constant"() <{value = dense<1.0> : tensor<4x4xf32>}>
      : () -> !xern.tensor<[<"M", 4>, <"K", 4>], f32>
  %1 = "xern.constant"() <{value = dense<2.0> : tensor<4x4xf32>}>
      : () -> !xern.tensor<[<"K", 4>, <"M", 4>], f32>
  %2 = "xern.constant"() <{value = dense<3.0> : tensor<4x4xf32>}>
      : () -> !xern.tensor<[<"K", 4>, <"M", 4>], f32>
  %3 = "xern.call"(%0, %1, %2) <{callee = @two_layer}>
      : (!xern.tensor<[<"M", 4>, <"K", 4>], f32>,
         !xern.tensor<[<"K", 4>, <"M", 4>], f32>,
         !xern.tensor<[<"K", 4>, <"M", 4>], f32>)
      -> !xern.tensor<[<"M", 4>, <"M", 4>], f32>
  "xern.return"(%3) : (!xern.tensor<[<"M", 4>, <"M", 4>], f32>) -> ()
}) : () -> ()
