#ifndef CEREBRASHLO_XERNIMPORT_TD
#define CEREBRASHLO_XERNIMPORT_TD

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"

//===----------------------------------------------------------------------===//
// The Xern import dialect (DESIGN.md §10, D12).
//
// A minimal CerebrasHLO-side mirror of the subset of XERN's `xern` dialect
// needed to *parse* Xern MLIR text at the interception point: the named-index
// tensor type and its index attribute. Xern ops are parsed generically — the
// dialect allows unknown operations — so CerebrasHLO need not link XERN's C++
// libraries. The XERN-side dump must emit ops in generic form.
//===----------------------------------------------------------------------===//

def XernImport_Dialect : Dialect {
  let name = "xern";
  let summary = "Import-side mirror of XERN's Xern dialect (D12).";
  let cppNamespace = "::cerebrashlo::xern";
  // The dialect implements parseType/printType manually so it can accept
  // XERN's three named-index tensor types (`xern.tensor`, the recsys
  // `xern.embedding_table`, and `xern.sparse_batch`) via the same parser —
  // they all carry an index list and element type, and the importer treats
  // them uniformly. Attributes use the default tablegen-generated path.
  let useDefaultTypePrinterParser = 0;
  let useDefaultAttributePrinterParser = 1;
  let extraClassDeclaration = [{
    mlir::Type parseType(mlir::DialectAsmParser &parser) const override;
    void printType(mlir::Type type,
                   mlir::DialectAsmPrinter &printer) const override;
  }];
}

class XernImport_Attr<string name, string attrMnemonic>
    : AttrDef<XernImport_Dialect, name> {
  let mnemonic = attrMnemonic;
}
class XernImport_Type<string name, string typeMnemonic>
    : TypeDef<XernImport_Dialect, name> {
  let mnemonic = typeMnemonic;
}

def XernImport_IndexAttr : XernImport_Attr<"Index", "index"> {
  let summary = "A named tensor dimension: #xern.index<\"Name\", size>.";
  let parameters = (ins "::mlir::StringAttr":$name, "int64_t":$size);
  let assemblyFormat = "`<` $name `,` $size `>`";
}

def XernImport_TensorType : XernImport_Type<"Tensor", "tensor"> {
  let summary = "A named-index dense tensor.";
  // Custom assembly: the index list may be empty (`<[], f32>` — a rank-0
  // scalar tensor, e.g. an `xern.rng` bound), which the default
  // comma-separated-list parser rejects.
  let parameters = (ins
      ArrayRefParameter<"::cerebrashlo::xern::IndexAttr">:$indices,
      "::mlir::Type":$elementType);
  let hasCustomAssemblyFormat = 1;
}

#endif // CEREBRASHLO_XERNIMPORT_TD
