// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// The quantize / dequantize family fold to identity on this f32-only
// device — `xat.quantize`, `xern.quantize`, `xern.dequantize`,
// `xern.uniform_quantize`, `xern.uniform_dequantize`, and a same-element-
// type `xern.convert`. After the fold the program is just the underlying
// compute graph (here gemm + add).

// CHECK: fabric.program dims
// CHECK-NOT: quantize
// CHECK-NOT: dequantize
// CHECK-NOT: convert
// CHECK-DAG: fabric.kernel @gemm
// CHECK-DAG: fabric.kernel @add
"xern.kernel"() ({
^entry(%X: !xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>,
       %W: !xern.tensor<[#xern.index<"D", 8>, #xern.index<"N", 8>], f32>):
  %Xq = "xern.quantize"(%X)
      : (!xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>)
      -> !xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>
  %Wd = "xern.dequantize"(%W)
      : (!xern.tensor<[#xern.index<"D", 8>, #xern.index<"N", 8>], f32>)
      -> !xern.tensor<[#xern.index<"D", 8>, #xern.index<"N", 8>], f32>
  %S = "xern.contract"(%Xq, %Wd) {contracted_indices = ["D"]}
      : (!xern.tensor<[#xern.index<"T", 8>, #xern.index<"D", 8>], f32>,
         !xern.tensor<[#xern.index<"D", 8>, #xern.index<"N", 8>], f32>)
      -> !xern.tensor<[#xern.index<"T", 8>, #xern.index<"N", 8>], f32>
  %Sc = "xern.convert"(%S)
      : (!xern.tensor<[#xern.index<"T", 8>, #xern.index<"N", 8>], f32>)
      -> !xern.tensor<[#xern.index<"T", 8>, #xern.index<"N", 8>], f32>
  %Y = "xern.add"(%Sc, %S)
      : (!xern.tensor<[#xern.index<"T", 8>, #xern.index<"N", 8>], f32>,
         !xern.tensor<[#xern.index<"T", 8>, #xern.index<"N", 8>], f32>)
      -> !xern.tensor<[#xern.index<"T", 8>, #xern.index<"N", 8>], f32>
  "xern.return"(%Y)
      : (!xern.tensor<[#xern.index<"T", 8>, #xern.index<"N", 8>], f32>) -> ()
}) {sym_name = "quant_folds"} : () -> ()
