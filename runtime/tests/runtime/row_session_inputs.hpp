#pragma once

#include "ftlpu/software/runtime/model_package.hpp"
#include <map>
#include <set>
#include <stdexcept>

namespace ftlpu::software::runtime::test {

// A row session is a linear series of independent external results plus
// internal SRAM-only handoffs. External operands are listed once, in model
// value order. Legacy packages still index the first invocation's bindings.
inline bool row_session_inputs(const ModelPackage& package,
                               const std::vector<std::string>& paths,
                               std::map<std::string,std::string>& inputs) {
    if (paths.empty() || paths.front()!="@row-session-v1") return false;
    if (package.model_name!="row_session" || package.architecture!="native_icu" ||
        package.invocations.size()<2 || !package.states.empty() || !package.tensors.empty() ||
        !package.embedding_lookups.empty() || !package.host_lm_heads.empty() ||
        !package.weight_pages.empty())
        throw std::invalid_argument("expected stateless row session");
    std::size_t index=1;
    std::set<std::string> results;
    for (const auto& v:package.values) {
        if (v.external_input) {
            if (v.external_output || index>=paths.size() || paths[index].starts_with("@") ||
                !inputs.emplace(v.name,paths[index]).second)
                throw std::invalid_argument("invalid row session operand");
            ++index;
        }
        if (v.external_output) results.insert(v.name);
    }
    if (index!=paths.size() || inputs.empty() || results.size()!=package.invocations.size())
        throw std::invalid_argument("row session external arity");
    std::set<std::string> seen;
    for (std::size_t i=0;i<package.invocations.size();++i) {
        const auto& call=package.invocations[i];
        for (const auto& ref:call.inputs)
            if (results.contains(ref.value))
                throw std::invalid_argument("a final row output cannot feed another request");
        for (const auto& ref:call.outputs) if (results.contains(ref.value)) {
            if (ref.value!="output"+std::to_string(i) || !seen.insert(ref.value).second)
                throw std::invalid_argument("unexpected row session output");
        }
        if (seen.size()!=i+1) throw std::invalid_argument("missing final row output");
    }
    return true;
}

} // namespace ftlpu::software::runtime::test
