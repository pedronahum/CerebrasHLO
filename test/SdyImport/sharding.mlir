// RUN: cerebras-hlo-opt %s | cerebras-hlo-opt | FileCheck %s
//
// SDY ingestion (DESIGN.md §10). A real `xernc lower
// --stop-after=manual-computation` dump keeps the full `sdy.mesh` op and the
// `#sdy.mesh` / `#sdy.sharding` pretty-form attributes — XERN feeds many
// backends and never strips sharding. The minimal `sdy` import dialect (D12)
// parses and round-trips them so a sharded dump reaches the --xern-to-fabric
// front door; `-allow-unregistered-dialect` would not (it covers unknown ops,
// not pretty-form dialect attributes).

// The mesh op is parsed generically; its #sdy.mesh attribute round-trips.
// CHECK: "sdy.mesh"
// CHECK-SAME: #sdy.mesh<["data"=2, "model"=4]>
"sdy.mesh"() <{mesh = #sdy.mesh<["data"=2, "model"=4]>, sym_name = "cluster"}> : () -> ()

// CHECK: "xern.kernel"
"xern.kernel"() <{sym_name = "k"}> ({
^entry(%a: !xern.tensor<[<"M", 4>, <"K", 4>], f32>,
       %b: !xern.tensor<[<"K", 4>, <"N", 4>], f32>):
  %c = "xern.contract"(%a, %b) <{contracted_indices = ["K"]}>
      : (!xern.tensor<[<"M", 4>, <"K", 4>], f32>,
         !xern.tensor<[<"K", 4>, <"N", 4>], f32>)
      -> !xern.tensor<[<"M", 4>, <"N", 4>], f32>
  "xern.return"(%c) : (!xern.tensor<[<"M", 4>, <"N", 4>], f32>) -> ()
  // Both the open `{?}` and the axis-bearing `{"model", ?}` dim shardings
  // round-trip.
  // CHECK: sdy.arg_shardings = [#sdy.sharding<@cluster, [{?}, {?}]>, #sdy.sharding<@cluster, [{"model", ?}]>]
}) {sdy.arg_shardings = [#sdy.sharding<@cluster, [{?}, {?}]>,
                         #sdy.sharding<@cluster, [{"model", ?}]>]} : () -> ()
