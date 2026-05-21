// RUN: cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s
//
// `xern.custom_call{call_target_name = "sc_embedding_lookup"}` (the
// Sparsecore embedding-lookup, also accessible via the special
// `xern.embedding_table` and `xern.sparse_batch` types) decomposes at the
// importer into gather + transpose + reduce — the combiner is taken from
// `backend_config`'s leading token (sum / mean / max). The original
// custom_call disappears.

// CHECK: fabric.program dims
// CHECK-NOT: custom_call
// CHECK-DAG: fabric.kernel @gather
// CHECK-DAG: fabric.kernel @transpose
// CHECK-DAG: fabric.kernel @reduce({{.*}}) {reduce_kind = "mean"}
// CHECK-DAG: fabric.collect "Y"
"xern.kernel"() ({
^entry(%table: !xern.embedding_table<[#xern.index<"V", 32>,
                                      #xern.index<"D", 16>], f32>,
       %ids:   !xern.sparse_batch<[#xern.index<"B", 8>,
                                   #xern.index<"M", 4>], i32>):
  %y = "xern.custom_call"(%table, %ids)
      {call_target_name = "sc_embedding_lookup",
       backend_config = "mean|32|16|false"}
      : (!xern.embedding_table<[#xern.index<"V", 32>,
                                #xern.index<"D", 16>], f32>,
         !xern.sparse_batch<[#xern.index<"B", 8>,
                             #xern.index<"M", 4>], i32>)
      -> !xern.tensor<[#xern.index<"B", 8>, #xern.index<"D", 16>], f32>
  "xern.return"(%y)
      : (!xern.tensor<[#xern.index<"B", 8>, #xern.index<"D", 16>], f32>) -> ()
}) {sym_name = "sc_lookup"} : () -> ()
