// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// xern.reduce with kind=4 (softmax) and a `scale` attribute lowers
// to @softmax carrying the scale on the fabric.kernel. The slice-3
// chained emitter reads this attribute and emits softmax_scale_q10
// = round(scale * 1024) into cslc_params. At d=64, 1/sqrt(d) = 0.125
// -> q10 = 128.

// CHECK: fabric.kernel @softmax{{.*}}scale = 1.250000e-01 : f32
"xern.kernel"() <{sym_name = "softmax_with_scale"}> ({
^entry(%X: !xern.tensor<[<"T", 16>, <"N", 16>], f32>):
  %Y = "xern.reduce"(%X) <{kind = 4 : i32, over_indices = ["N"],
                            scale = 0.125 : f32}>
      : (!xern.tensor<[<"T", 16>, <"N", 16>], f32>)
      -> !xern.tensor<[<"T", 16>, <"N", 16>], f32>
  "xern.return"(%Y) : (!xern.tensor<[<"T", 16>, <"N", 16>], f32>) -> ()
}) : () -> ()
