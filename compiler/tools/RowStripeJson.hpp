#pragma once
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
namespace ftlpu::row_stripe {
// External legacy archives lack the typed column description. A freshly
// compiled binding must provide it for every non-contiguous activation.
enum class ColumnSchema { LegacyAllowed, Typed };
inline Plan read_bindings(const llvm::json::Object& graph, ColumnSchema schema) {
    auto get = [](const llvm::json::Object& o, llvm::StringRef k) {
        auto n = o.getInteger(k);
        require(n && *n >= 0, "invalid " + k.str());
        return static_cast<Size>(*n);
    };
    std::stringstream fields;
    for (bool input : {true, false}) {
        const auto* bindings = graph.getArray(input ? "input_sources" : "final_output_sources");
        require(bindings, "missing bindings in graph plan");
        for (const auto& value : *bindings) {
            const auto* b = value.getAsObject();
            require(b && b->getString("dtype"), "missing binding dtype");
            const auto* dims = b->getArray("shape");
            require(dims && dims->size() == 2, "expected rank-two bindings");
            fields << (input ? "input" : "output") << '\t'
                   << get(*b, input ? "binding_index" : "index") << '\t'
                   << b->getString("dtype")->str();
            if (input) {
                const auto arg = get(*b, "logical_argument");
                fields << '\t' << arg << '\t' << get(*b, "source_offset");
            }
            for (const auto& dim : *dims) {
                auto n = dim.getAsInteger();
                require(n && *n > 0, "invalid binding shape");
                fields << '\t' << *n;
            }
            if (input) {
                const auto contiguous = b->getBoolean("source_contiguous");
                require(contiguous.has_value(), "missing source_contiguous");
                fields << '\t' << *contiguous;
            }
            fields << '\n';
        }
    }
    auto plan = Plan::read(fields);
    // Shape, type, complete disjoint coverage and tail padding have been
    // established by Plan::read. Check the exact parent and transform too.
    Size padded = 0;
    for (const auto& [id, in] : plan.inputs)
        if (in.argument == 0) padded = std::max(padded, in.offset + in.cols);
    for (const auto& value : *graph.getArray("input_sources")) {
        const auto& entry = *value.getAsObject();
        const auto& in = plan.inputs.at(get(entry, "binding_index"));
        if (in.argument != 0) continue;
        if (entry.get("column_view")) {
            auto view = columnView(0, plan.width, in.offset, in.cols);
            // Projection preparation may apply an identity row slice
            // after the split. Accept exactly one complete, unit-stride
            // run over this band. An offset, partial run, reorder or
            // further transform is not a row-compatible source.
            const auto identity = "/indices@" + std::to_string(in.offset) +
                                  ":0,1," + std::to_string(in.rows * in.cols);
            const auto supplied = entry.getString("column_view");
            auto matches = [&](const std::string& band) {
                return supplied == llvm::StringRef(band) ||
                       supplied == llvm::StringRef(band + identity);
            };
            // An independently padded K operand is zero-extended before
            // being split. Its parent must start at logical column zero
            // and end at the end of the final physical band.
            const bool expanded = padded > plan.width &&
                matches(columnView(0, plan.width, 0, padded) +
                        columnView(0, padded, in.offset, in.cols));
            require(!in.contiguous && entry.size() == 7 && (matches(view) || expanded),
                    "invalid activation column view");
        } else {
            require(entry.size() == 6 && (in.contiguous || schema == ColumnSchema::LegacyAllowed),
                    "unsupported activation view");
        }
    }
    return plan;
}

inline Plan read_graph(const fs::path& path, ColumnSchema schema = ColumnSchema::LegacyAllowed) {
    auto buffer = llvm::MemoryBuffer::getFile(path.string());
    require(bool(buffer), "cannot open graph plan");
    auto json = llvm::json::parse((*buffer)->getBuffer());
    if (!json) throw std::runtime_error(llvm::toString(json.takeError()));
    const auto* graph = json->getAsObject();
    require(graph != nullptr, "expected an object in graph plan");
    return read_bindings(*graph, schema);
}
} // namespace ftlpu::row_stripe
