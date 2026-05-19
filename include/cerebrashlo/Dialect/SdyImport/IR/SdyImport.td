#ifndef CEREBRASHLO_SDYIMPORT_TD
#define CEREBRASHLO_SDYIMPORT_TD

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"

//===----------------------------------------------------------------------===//
// The SDY import dialect (DESIGN.md §10, D12 — SDY ingestion).
//
// A minimal CerebrasHLO-side mirror of the subset of Shardy (`sdy`) needed to
// *parse* a XERN dump that carries sharding (a `xernc lower
// --stop-after=manual-computation` dump keeps the full `sdy.mesh` op and the
// `#sdy.sharding` attributes — XERN feeds many backends and never strips
// sharding). CerebrasHLO does not register SDY's ops or honour its semantics
// mechanically: the `sdy.mesh` op is parsed generically (the dialect allows
// unknown operations) and the two pretty-form attributes — `#sdy.mesh` and
// `#sdy.sharding` — are mirrored here only so the parser does not reject them.
//
// Why a dialect at all: `-allow-unregistered-dialect` covers unknown *ops*,
// not pretty-form dialect *attributes*. `#sdy.mesh<...>` / `#sdy.sharding<...>`
// must be registered, with custom parsers — their nested grammar cannot be
// expressed in a TableGen `assemblyFormat`.
//
// The `--xern-to-fabric` front door reads XERN's friendlier native
// `arg_shardings` (plain builtin attrs, named indices) as the sharding-intent
// source; `sdy.mesh` supplies the per-axis sizes. See [[cerebras-execution-model]]
// for why the mapping is semantic, not mechanical.
//===----------------------------------------------------------------------===//

def SdyImport_Dialect : Dialect {
  let name = "sdy";
  let summary = "Import-side mirror of the Shardy (sdy) dialect (D12).";
  let cppNamespace = "::cerebrashlo::sdy";
  let useDefaultAttributePrinterParser = 1;
}

class SdyImport_Attr<string name, string attrMnemonic>
    : AttrDef<SdyImport_Dialect, name> {
  let mnemonic = attrMnemonic;
}

def SdyImport_MeshAttr : SdyImport_Attr<"Mesh", "mesh"> {
  let summary = "A device mesh: #sdy.mesh<[\"data\"=2, \"model\"=4]>.";
  let description = [{
    The named axes of a logical device mesh and their sizes. CerebrasHLO reads
    a mesh only to recover the size of an axis named by an `arg_shardings`
    entry — the shard *factor* (DESIGN.md §17, [[cerebras-execution-model]]).
  }];
  let parameters = (ins
      ArrayRefParameter<"::mlir::StringAttr">:$axisNames,
      ArrayRefParameter<"int64_t">:$axisSizes);
  let hasCustomAssemblyFormat = 1;
  let extraClassDeclaration = [{
    /// The size of the axis named `name`, or 0 if the mesh has no such axis.
    int64_t getAxisSize(::llvm::StringRef name) const;
  }];
}

def SdyImport_ShardingAttr : SdyImport_Attr<"Sharding", "sharding"> {
  let summary = "A tensor sharding: #sdy.sharding<@mesh, [{?}, {\"model\", ?}]>.";
  let description = [{
    The positional SDY sharding of one tensor: a mesh symbol followed by one
    dimension-sharding per tensor dimension. Each dimension sharding is the
    list of mesh axes it is split over, with `?` marking an open dimension.
    Mirrored only so a dump parses — CerebrasHLO consumes XERN's native
    `arg_shardings` instead, so the contents are kept verbatim, not interpreted.
  }];
  let parameters = (ins
      "::mlir::FlatSymbolRefAttr":$mesh,
      "::mlir::ArrayAttr":$dimShardings);
  let hasCustomAssemblyFormat = 1;
}

#endif // CEREBRASHLO_SDYIMPORT_TD
