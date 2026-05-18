#ifndef CEREBRASHLO_FABRIC_TYPES_TD
#define CEREBRASHLO_FABRIC_TYPES_TD

include "FabricDialect.td"

//===----------------------------------------------------------------------===//
// Fabric types (DESIGN.md §5.1).
//===----------------------------------------------------------------------===//

def Fabric_DTensorType : Fabric_Type<"DTensor", "dtensor"> {
  let summary = "A tensor distributed over a PE rectangle.";
  let description = [{
    A logical tensor living on the wafer, parameterised by element type,
    static shape, and a per-dimension shard `layout` (DESIGN.md §17, D14):
    `layout[i]` is how many ways dimension `i` is split across the PE grid.
    An empty layout — the assembly default — means **unsharded**: the tensor
    is resident on a single PE (the P1 behaviour). A non-empty layout has the
    same rank as the shape.

    Examples: `!fabric.dtensor<f32, [64, 16]>` is unsharded;
    `!fabric.dtensor<f32, [64, 16], shard [4, 1]>` splits the 64 rows across
    four PEs.
  }];
  let parameters = (ins "::mlir::Type":$elementType,
                        ArrayRefParameter<"int64_t">:$shape,
                        OptionalArrayRefParameter<"int64_t">:$layout);
  let assemblyFormat =
      "`<` $elementType `,` `[` $shape `]` "
      "(`,` `shard` `[` $layout^ `]`)? `>`";
}

def Fabric_ColorType : Fabric_Type<"Color", "color"> {
  let summary = "A fabric routing color.";
  let description = [{
    A routable logical wire id. Allocated by the color-allocation pass at P4
    (DESIGN.md §5.3); defined here for strawman completeness.
  }];
}

#endif // CEREBRASHLO_FABRIC_TYPES_TD
