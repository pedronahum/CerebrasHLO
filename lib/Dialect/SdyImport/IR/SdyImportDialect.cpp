//===- SdyImportDialect.cpp - SDY import dialect --------------------------===//
//
// Parsers/printers for the two pretty-form SDY attributes CerebrasHLO must
// accept in a XERN dump (DESIGN.md §10 — SDY ingestion). The grammars are
// nested ("name"=N pairs; brace-delimited per-dimension axis lists), so they
// are hand-written rather than expressed as TableGen `assemblyFormat`s.
//
//===----------------------------------------------------------------------===//
#include "cerebrashlo/Dialect/SdyImport/IR/SdyImport.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

#include "cerebrashlo/Dialect/SdyImport/IR/SdyImportDialect.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "cerebrashlo/Dialect/SdyImport/IR/SdyImportAttrs.cpp.inc"

using namespace mlir;
using namespace cerebrashlo::sdy;

void SdyImportDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "cerebrashlo/Dialect/SdyImport/IR/SdyImportAttrs.cpp.inc"
      >();
  // The `sdy.mesh` op is parsed generically — CerebrasHLO mirrors only the
  // attributes a dump carries, never SDY's ops (D12).
  allowUnknownOperations();
}

//===----------------------------------------------------------------------===//
// MeshAttr — #sdy.mesh<["data"=2, "model"=4]>
//===----------------------------------------------------------------------===//

int64_t MeshAttr::getAxisSize(StringRef name) const {
  for (auto [axis, size] : llvm::zip(getAxisNames(), getAxisSizes()))
    if (axis.getValue() == name)
      return size;
  return 0;
}

Attribute MeshAttr::parse(AsmParser &parser, Type) {
  if (parser.parseLess() || parser.parseLSquare())
    return {};
  SmallVector<StringAttr> names;
  SmallVector<int64_t> sizes;
  if (failed(parser.parseOptionalRSquare())) {
    do {
      std::string name;
      int64_t size = 0;
      if (parser.parseString(&name) || parser.parseEqual() ||
          parser.parseInteger(size))
        return {};
      names.push_back(parser.getBuilder().getStringAttr(name));
      sizes.push_back(size);
    } while (succeeded(parser.parseOptionalComma()));
    if (parser.parseRSquare())
      return {};
  }
  if (parser.parseGreater())
    return {};
  return MeshAttr::get(parser.getContext(), names, sizes);
}

void MeshAttr::print(AsmPrinter &printer) const {
  printer << "<[";
  llvm::interleaveComma(llvm::zip(getAxisNames(), getAxisSizes()), printer,
                        [&](auto pair) {
                          printer << '"' << std::get<0>(pair).getValue()
                                  << "\"=" << std::get<1>(pair);
                        });
  printer << "]>";
}

//===----------------------------------------------------------------------===//
// ShardingAttr — #sdy.sharding<@mesh, [{?}, {"model", ?}]>
//===----------------------------------------------------------------------===//

Attribute ShardingAttr::parse(AsmParser &parser, Type) {
  StringAttr meshName;
  if (parser.parseLess() || parser.parseOptionalSymbolName(meshName) ||
      parser.parseComma() || parser.parseLSquare())
    return {};

  // Each dimension sharding is `{ (axis (, axis)*)? }`; an axis is a string
  // literal or `?` (an open dimension). The contents are kept verbatim — a
  // `?` is stored as the StringAttr "?".
  SmallVector<Attribute> dims;
  if (failed(parser.parseOptionalRSquare())) {
    do {
      if (parser.parseLBrace())
        return {};
      SmallVector<Attribute> axes;
      if (failed(parser.parseOptionalRBrace())) {
        do {
          if (succeeded(parser.parseOptionalQuestion())) {
            axes.push_back(parser.getBuilder().getStringAttr("?"));
          } else {
            std::string axis;
            if (parser.parseString(&axis))
              return {};
            axes.push_back(parser.getBuilder().getStringAttr(axis));
          }
        } while (succeeded(parser.parseOptionalComma()));
        if (parser.parseRBrace())
          return {};
      }
      dims.push_back(parser.getBuilder().getArrayAttr(axes));
    } while (succeeded(parser.parseOptionalComma()));
    if (parser.parseRSquare())
      return {};
  }
  if (parser.parseGreater())
    return {};

  return ShardingAttr::get(parser.getContext(),
                           FlatSymbolRefAttr::get(meshName),
                           ArrayAttr::get(parser.getContext(), dims));
}

void ShardingAttr::print(AsmPrinter &printer) const {
  printer << '<' << getMesh() << ", [";
  llvm::interleaveComma(getDimShardings(), printer, [&](Attribute dim) {
    printer << '{';
    llvm::interleaveComma(cast<ArrayAttr>(dim), printer, [&](Attribute axis) {
      StringRef name = cast<StringAttr>(axis).getValue();
      if (name == "?")
        printer << '?';
      else
        printer << '"' << name << '"';
    });
    printer << '}';
  });
  printer << "]>";
}
