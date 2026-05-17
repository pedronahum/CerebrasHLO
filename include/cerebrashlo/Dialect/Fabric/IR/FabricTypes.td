#ifndef CEREBRASHLO_FABRIC_TYPES_TD
#define CEREBRASHLO_FABRIC_TYPES_TD

include "FabricDialect.td"

//===----------------------------------------------------------------------===//
// Fabric types (DESIGN.md §5.1).
//===----------------------------------------------------------------------===//

def Fabric_DTensorType : Fabric_Type<"DTensor", "dtensor"> {
  let summary = "A tensor resident on a PE rectangle.";
  let description = [{
    A logical tensor living on the wafer. The §5.1 strawman parameterises a
    dtensor by element type, static shape, and a per-axis distribution
    `layout`. P1 targets a single PE rectangle, where every axis is resident
    in per-PE memory; the explicit `layout` attribute is introduced at P3 when
    tensors span multiple PEs.
  }];
  let parameters = (ins "::mlir::Type":$elementType,
                        ArrayRefParameter<"int64_t">:$shape);
  let assemblyFormat = "`<` $elementType `,` `[` $shape `]` `>`";
}

def Fabric_ColorType : Fabric_Type<"Color", "color"> {
  let summary = "A fabric routing color.";
  let description = [{
    A routable logical wire id. Allocated by the color-allocation pass at P4
    (DESIGN.md §5.3); defined here for strawman completeness.
  }];
}

#endif // CEREBRASHLO_FABRIC_TYPES_TD
