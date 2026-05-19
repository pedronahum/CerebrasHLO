//===- XernImportDialect.cpp - Xern import dialect ------------------------===//
#include "cerebrashlo/Dialect/XernImport/IR/XernImport.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

#include "cerebrashlo/Dialect/XernImport/IR/XernImportDialect.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "cerebrashlo/Dialect/XernImport/IR/XernImportAttrs.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "cerebrashlo/Dialect/XernImport/IR/XernImportTypes.cpp.inc"

using namespace cerebrashlo::xern;

void XernImportDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "cerebrashlo/Dialect/XernImport/IR/XernImportAttrs.cpp.inc"
      >();
  addTypes<
#define GET_TYPEDEF_LIST
#include "cerebrashlo/Dialect/XernImport/IR/XernImportTypes.cpp.inc"
      >();
  // Xern ops are parsed generically — CerebrasHLO mirrors only the types it
  // needs and walks ops by name (D12). The XERN dump emits generic op form.
  allowUnknownOperations();
}

//===----------------------------------------------------------------------===//
// TensorType — !xern.tensor<[<"M", 2>, ...], f32>  (the index list may be
// empty: !xern.tensor<[], f32> is a rank-0 scalar).
//===----------------------------------------------------------------------===//

mlir::Type TensorType::parse(mlir::AsmParser &parser) {
  if (parser.parseLess() || parser.parseLSquare())
    return {};
  llvm::SmallVector<IndexAttr> indices;
  if (failed(parser.parseOptionalRSquare())) {
    do {
      // Accept either the bare `<"Name", size>` form a xernc dump emits, or
      // the attribute form `#xern.index<...>`.
      mlir::Attribute attr;
      mlir::OptionalParseResult res = parser.parseOptionalAttribute(attr);
      if (res.has_value()) {
        if (failed(*res) || !mlir::isa<IndexAttr>(attr))
          return {};
        indices.push_back(mlir::cast<IndexAttr>(attr));
        continue;
      }
      std::string name;
      int64_t size = 0;
      if (parser.parseLess() || parser.parseString(&name) ||
          parser.parseComma() || parser.parseInteger(size) ||
          parser.parseGreater())
        return {};
      indices.push_back(IndexAttr::get(parser.getContext(),
                                       parser.getBuilder().getStringAttr(name),
                                       size));
    } while (succeeded(parser.parseOptionalComma()));
    if (parser.parseRSquare())
      return {};
  }
  mlir::Type elementType;
  if (parser.parseComma() || parser.parseType(elementType) ||
      parser.parseGreater())
    return {};
  return TensorType::get(parser.getContext(), indices, elementType);
}

void TensorType::print(mlir::AsmPrinter &printer) const {
  printer << "<[";
  llvm::interleaveComma(getIndices(), printer, [&](IndexAttr idx) {
    printer << '<' << '"' << idx.getName().getValue() << "\", " << idx.getSize()
            << '>';
  });
  printer << "], " << getElementType() << '>';
}
