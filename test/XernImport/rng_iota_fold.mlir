// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// `xern.iota` and `xern.rng` are deterministic from attrs (rng takes two
// scalar `xern.constant` bounds plus a `distribution` attr). The importer
// materialises them at compile time as `xern.constant`s — host-supplied
// dense buffers — so the rest of the pipeline handles them like any input.

// CHECK: fabric.program dims
// CHECK-NOT: xern.iota
// CHECK-NOT: xern.rng
// CHECK-DAG: xern.host_constants
// CHECK-DAG: fabric.kernel @add
// CHECK-DAG: fabric.collect "Y"
"xern.kernel"() ({
  %a = "xern.constant"() <{value = dense<0.0> : tensor<f32>}>
      : () -> !xern.tensor<[], f32>
  %b = "xern.constant"() <{value = dense<1.0> : tensor<f32>}>
      : () -> !xern.tensor<[], f32>
  %r = "xern.rng"(%a, %b) <{distribution = "uniform"}>
      : (!xern.tensor<[], f32>, !xern.tensor<[], f32>)
      -> !xern.tensor<[#xern.index<"T", 4>, #xern.index<"D", 8>], f32>
  %i = "xern.iota"() <{iota_dimension = 0 : i64}>
      : () -> !xern.tensor<[#xern.index<"T", 4>, #xern.index<"D", 8>], f32>
  %y = "xern.add"(%r, %i)
      : (!xern.tensor<[#xern.index<"T", 4>, #xern.index<"D", 8>], f32>,
         !xern.tensor<[#xern.index<"T", 4>, #xern.index<"D", 8>], f32>)
      -> !xern.tensor<[#xern.index<"T", 4>, #xern.index<"D", 8>], f32>
  "xern.return"(%y)
      : (!xern.tensor<[#xern.index<"T", 4>, #xern.index<"D", 8>], f32>) -> ()
}) {sym_name = "rng_iota"} : () -> ()
