#pragma once
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
namespace ftlpu::row_stripe {
inline Plan read_graph(const fs::path& path) {
    auto buffer = llvm::MemoryBuffer::getFile(path.string());
    require(bool(buffer), "cannot open graph plan");
    auto json = llvm::json::parse((*buffer)->getBuffer());
    if (!json) throw std::runtime_error(llvm::toString(json.takeError()));
    const auto* graph = json->getAsObject();
    require(graph != nullptr, "expected an object in graph plan");
    auto get = [](const llvm::json::Object& o, llvm::StringRef k) {
        auto n = o.getInteger(k);
        require(n && *n >= 0, "invalid " + k.str());
        return static_cast<Size>(*n);
    };
    std::stringstream fields;
    for (bool input : {true, false}) {
        const auto* bindings = graph->getArray(input ? "input_sources" : "final_output_sources");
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
                // Unknown transforms must not be silently interpreted as column slices.
                require(arg != 0 || b->size() == 6, "unsupported activation view");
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
    return Plan::read(fields);
}
} // namespace ftlpu::row_stripe
