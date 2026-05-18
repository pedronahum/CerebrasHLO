#ifndef CEREBRASHLO_FABRIC_OPS_TD
#define CEREBRASHLO_FABRIC_OPS_TD

include "FabricDialect.td"
include "FabricTypes.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// Fabric ops (DESIGN.md §5.1 strawman).
//
// P1 implements the strawman's structure. Routing/scheduling ops (route,
// redist, task) are defined for completeness but exercised only from P4.
//===----------------------------------------------------------------------===//

def Fabric_YieldOp : Fabric_Op<"yield", [Pure, Terminator,
    HasParent<"RectOp">, ReturnLike]> {
  let summary = "Region terminator for fabric.rect.";
  let arguments = (ins Variadic<AnyType>:$operands);
  let assemblyFormat = "($operands^ `:` type($operands))? attr-dict";
  let builders = [OpBuilder<(ins), [{ /* no operands */ }]>];
}

def Fabric_ProgramOp : Fabric_Op<"program", [
    IsolatedFromAbove, SingleBlock, NoTerminator]> {
  let summary = "Top-level container for one wafer program.";
  let description = [{
    `fabric_dims` is the reserved fabric region [width, height] that every
    rectangle must fit within (DESIGN.md §5.1, verifier invariant 4).
  }];
  let arguments = (ins DenseI64ArrayAttr:$fabric_dims);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "`dims` $fabric_dims attr-dict-with-keyword $body";
  let hasVerifier = 1;
}

def Fabric_RectOp : Fabric_Op<"rect", [
    SingleBlockImplicitTerminator<"YieldOp">]> {
  let summary = "Binds its body to one PE rectangle.";
  let description = [{
    `shape` is the rectangle [width, height], fixed at kernel-selection time.
    `origin` is its [x, y] on the fabric, assigned by the placement pass —
    placement mutates this attribute in place (DESIGN.md §5.2, D9). An absent
    `origin` means the rectangle is not yet placed.
  }];
  let arguments = (ins DenseI64ArrayAttr:$shape,
                       OptionalAttr<DenseI64ArrayAttr>:$origin);
  let results = (outs Variadic<Fabric_DTensorType>:$results);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = [{
    `shape` $shape (`origin` $origin^)? attr-dict-with-keyword $body
    (`->` type($results)^)?
  }];
  let hasVerifier = 1;
}

def Fabric_DistOp : Fabric_Op<"dist", []> {
  let summary = "Host -> fabric ingest: produce a dtensor from a host array.";
  let description = [{
    Represents the host-to-fabric boundary. `name` is the host-visible symbol
    the runtime copies into (DESIGN.md §5.1).
  }];
  let arguments = (ins StrAttr:$name);
  let results = (outs Fabric_DTensorType:$result);
  let assemblyFormat = "$name attr-dict `:` type($result)";
}

def Fabric_CollectOp : Fabric_Op<"collect", []> {
  let summary = "Fabric -> host egress: collect a dtensor to a host array.";
  let arguments = (ins StrAttr:$name, Fabric_DTensorType:$value);
  let assemblyFormat = "$name `,` $value attr-dict `:` type($value)";
}

def Fabric_KernelOp : Fabric_Op<"kernel", []> {
  let summary = "Invoke a spatial kernel template (DESIGN.md §6.1).";
  let description = [{
    Names a kernel template by symbol. P1 runs a single template on the
    enclosing rectangle; the declared-interface verification of §6.1 (D11)
    arrives with the kernel registry.
  }];
  let arguments = (ins FlatSymbolRefAttr:$callee,
                       Variadic<Fabric_DTensorType>:$inputs);
  let results = (outs Variadic<Fabric_DTensorType>:$outputs);
  let assemblyFormat = [{
    $callee `(` $inputs `)` attr-dict
    `:` functional-type($inputs, $outputs)
  }];
}

def Fabric_RouteOp : Fabric_Op<"route", []> {
  let summary = "Carry a dtensor between PE rectangles over a fabric color.";
  let description = [{
    Moves the `source` dtensor from its producing rectangle to a consumer.
    `window` is the `[start, end)` pipeline-stage interval the route occupies
    (DESIGN.md §5.5). `color` is the fabric color assigned in place by the
    color-allocation pass (§5.3); an absent `color` means unallocated. Two
    routes whose windows overlap must receive different colors.
  }];
  let arguments = (ins Fabric_DTensorType:$source,
                       OptionalAttr<DenseI64ArrayAttr>:$window,
                       OptionalAttr<I64Attr>:$color);
  let results = (outs Fabric_DTensorType:$result);
  let assemblyFormat = [{
    $source (`window` $window^)? (`color` $color^)? attr-dict
    `:` type($source) `->` type($result)
  }];
  let hasVerifier = 1;
}

def Fabric_RelayoutOp : Fabric_Op<"relayout", [Pure]> {
  let summary = "Re-shard a dtensor on-fabric to a different layout.";
  let description = [{
    A *spatial* re-layout (DESIGN.md §17.3): moves the elements of `source`
    between PEs so the result carries the same logical tensor — same element
    type and shape — under a different shard `layout`. This is on-fabric
    routing, never a host gather.

    The redist-legalisation pass inserts a `relayout` wherever a producer's
    layout and a consumer's required layout genuinely disagree, and drops any
    `relayout` whose source and result layouts are identical (a no-op). The
    composer lowers a surviving `relayout` to spatial routing (§17.5 step 5).
  }];
  let arguments = (ins Fabric_DTensorType:$source);
  let results = (outs Fabric_DTensorType:$result);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
  let hasVerifier = 1;
  let hasFolder = 1;
}

#endif // CEREBRASHLO_FABRIC_OPS_TD
