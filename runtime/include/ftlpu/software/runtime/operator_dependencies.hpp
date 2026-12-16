#pragma once

#include "ftlpu/software/runtime/operator_map.hpp"
#include <algorithm>
#include <map>
#include <ostream>
#include <set>
#include <string>
#include <string_view>
#include <tuple>

namespace ftlpu::software::runtime::operator_graph {

// IDs are local to the program (or rebuilt template). The viewer adds the
// invocation, group, page and task before joining actual launches.
inline std::string id(const auto &r) {
    return std::string(r.scope) + "/" + std::to_string(r.block) + "/" +
           r.op + "/" + std::to_string(r.panel);
}

struct Node {
    std::string scope, op;
    std::size_t block;
    unsigned panel;
    OperatorTile region;
    std::set<std::string> inputs;
};

inline void write(std::ostream &out, const OperatorMap &map) {
    std::map<std::string, Node> nodes;
    auto add = [&](const auto &r) -> Node & {
        auto [it, fresh] = nodes.try_emplace(id(r), Node{r.scope, r.op, r.block, r.panel, r.tile, {}});
        auto &region = it->second.region;
        // One panel can comprise several K runs or multiple output stripes.
        auto merge = [](unsigned &base, unsigned &size, unsigned begin, unsigned extent) {
            const auto end = std::max(base + size, begin + extent);
            base = std::min(base, begin);
            size = end - base;
        };
        if (!fresh && r.tile.m) {
            merge(region.m_begin, region.rows, r.tile.m_begin, r.tile.rows);
            merge(region.n_begin, region.columns, r.tile.n_begin, r.tile.columns);
            merge(region.k_begin, region.depth, r.tile.k_begin, r.tile.depth);
        }
        return it->second;
    };
    // INT8 scales are shared across panels, not a matrix region.
    for (const auto &r : map.runs)
        if (std::string_view(r.stream) != "Parameter") add(r);
    for (const auto &r : map.bindings) {
        const std::string_view role(r.role);
        if (role == "scale") continue;
        auto &node = add(r);
        if (role == "weight" || role == "zero" ||
            (role == "activation" && node.op != "Down"))
            node.inputs.insert(id(r) + "/" + r.role);
    }
    for (const auto &r : map.runs) {
        if (std::string_view(r.stream) != "Parameter") continue;
        for (auto &[name,n] : nodes)
            if (n.scope == r.scope && n.block == r.block && n.op == r.op)
                n.inputs.insert(id(r) + "/scale");
    }

    // A dispatch and combine are one-to-many and many-to-one respectively.
    // Repeated task templates are instantiated only in their matched page.
    using Edge = std::tuple<std::string,std::string,std::string,std::string>;
    std::set<Edge> edges;
    std::map<std::string,std::vector<std::string>> producers;
    for (const auto &[key,n] : nodes) producers[n.op].push_back(key);
    for (auto &[to,n] : nodes) {
        const auto &t = n.region;
        const auto link = [&](const std::string &from, const char *kind, const char *role) {
            if (from == to) return;
            edges.emplace(from, to, kind, role);
            if (std::string_view(kind) == "RAW") n.inputs.insert(from+"/out");
        };
        auto same = [&](const char *op, const char *kind, const char *role) {
            for (const auto &from : producers[op]) {
                const auto &p = nodes.at(from);
                if (p.scope == n.scope && p.block == n.block) link(from, kind, role);
            }
        };
        if (n.op == "ScorePack") same("Router","RAW","scores");
        if (n.op == "TopK") {
            if (n.scope == "router") {
                for (const auto &from : producers["Router"])
                    if (nodes.at(from).scope == n.scope) link(from,"RAW","scores");
            } else {
                const auto pack = n.scope+"/"+std::to_string(n.block)+"/ScorePack/0";
                same(nodes.contains(pack) ? "ScorePack" : "Router","RAW","scores");
            }
        }
        if (n.op == "Plan") same("TopK","RAW","assignments");
        if (n.op == "Dispatch") same("Plan","CONTROL","plan");
        if (n.scope == "page" && n.op == "Router")
            for (const auto &from : producers["TopK"])
                if (nodes.at(from).scope == "router") link(from,"CONTROL","selection");
        if (n.scope == "task") {
            if (n.op == "Gate" || n.op == "Up" || n.op == "Restore")
                for (const auto &from : producers["Dispatch"])
                    if (nodes.at(from).scope == "page" && nodes.at(from).block == n.block)
                        link(from,"CONTROL","dispatch");
            if (n.op == "Down") {
                if (n.panel) link("task/"+std::to_string(n.block)+"/Down/"+std::to_string(n.panel-1),
                                  "RAW","accumulator");
                else same("Restore","RAW","accumulator");
            }
            if (n.op == "Restore" && n.block)
                for (const auto &from : producers["Down"]) {
                    const auto &p = nodes.at(from);
                    if (p.scope == n.scope && p.block+1 == n.block &&
                        p.region.k_begin+p.region.depth == p.region.k)
                        link(from,"RAW","partial");
                }
        }
        if (n.op == "Combine")
            for (const auto &from : producers["Down"]) {
                const auto &p = nodes.at(from);
                if (p.scope == "task" && p.block == n.block &&
                    p.region.k_begin+p.region.depth == p.region.k) link(from,"RAW","expert_output");
            }
        const auto overlap = [](unsigned x,unsigned w,unsigned y,unsigned h) {
            return x < y+h && y < x+w;
        };
        auto connect = [&](const char *op, const char *role, bool reduction) {
            for (const auto &from : producers[op]) {
                const auto &p = nodes.at(from);
                if (n.scope != p.scope || (n.scope == "task" ? p.block != n.block : p.block > n.block)) continue;
                const auto &s = p.region;
                if (!overlap(s.m_begin,s.rows,t.m_begin,t.rows)) continue;
                if (reduction) {
                    if (p.block < n.block && s.n_begin == t.n_begin && s.k_begin+s.depth == t.k_begin)
                        link(from,"RAW",role);
                } else if (s.k_begin+s.depth == s.k &&
                           overlap(s.n_begin,s.columns,n.op=="Down"?t.k_begin:t.n_begin,
                                   n.op=="Down"?t.depth:t.columns))
                    link(from,"RAW",role);
            }
        };
        if (n.op == "SwiGLU") {
            connect("Gate","gate",false);
            connect("Up","up",false);
        }
        if (n.op == "Down") connect("SwiGLU","activation",false);
        if (n.scope == "block" && t.k_begin) connect(n.op.c_str(),"accumulator",true);
    }
    out << "\"operators\":[";
    bool comma = false;
    for (const auto &[name,n] : nodes) {
        if (comma) out << ',';
        comma = true;
        out << "{\"operator_id\":\"" << name << "\",\"input_tensors\":[";
        bool sep = false;
        for (const auto &input : n.inputs) {
            if (sep) out << ',';
            sep = true;
            out << '"' << input << '"';
        }
        out << "],\"output_tensors\":[\"" << name << "/out\"]}";
    }
    out << "],\"dependencies\":[";
    comma = false;
    for (const auto &[from,to,kind,role] : edges) {
        if (comma) out << ',';
        comma = true;
        out << "{\"producer_id\":\"" << from << "\",\"consumer_id\":\"" << to
            << "\",\"type\":\"" << kind << "\",\"role\":\"" << role << '"';
        if (kind == "RAW") out << ",\"tensor_id\":\"" << from << "/out\"";
        out << '}';
    }
    out << "],";
}
} // namespace ftlpu::software::runtime::operator_graph
