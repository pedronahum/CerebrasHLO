#ifndef CEREBRASHLO_FABRIC_DIALECT_TD
#define CEREBRASHLO_FABRIC_DIALECT_TD

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"

//===----------------------------------------------------------------------===//
// The Fabric dialect — CerebrasHLO's core IR (DESIGN.md §5).
//
// Models the Cerebras Wafer-Scale Engine directly: PE rectangles, distributed
// tensor layouts, fabric colors/routes, DSDs, and dataflow tasks.
//===----------------------------------------------------------------------===//

def Fabric_Dialect : Dialect {
  let name = "fabric";
  let summary = "The Cerebras wafer made explicit.";
  let description = [{
    The Fabric dialect is CerebrasHLO's core IR. Placement, routing, color
    allocation, and scheduling all operate here. See DESIGN.md §5.
  }];
  let cppNamespace = "::cerebrashlo::fabric";
  let useDefaultTypePrinterParser = 1;
}

class Fabric_Op<string mnemonic, list<Trait> traits = []>
    : Op<Fabric_Dialect, mnemonic, traits>;

class Fabric_Type<string name, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<Fabric_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

#endif // CEREBRASHLO_FABRIC_DIALECT_TD
