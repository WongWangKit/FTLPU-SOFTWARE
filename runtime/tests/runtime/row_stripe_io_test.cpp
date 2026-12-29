#include "row_stripe_io.hpp"

#include <iostream>

#ifdef FTLPU_ROW_STRIPE_LLVM_JSON
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#endif

using namespace ftlpu::row_stripe;

#ifdef FTLPU_ROW_STRIPE_LLVM_JSON
#include "../../../compiler/tools/RowStripeJson.hpp"
#endif

static Plan read_plan(const fs::path& path) {
    if (path.extension() == ".json") {
#ifdef FTLPU_ROW_STRIPE_LLVM_JSON
        return read_graph(path);
#else
        throw std::runtime_error("use the exported TSV or build with FTLPU_ROW_STRIPE_LLVM_JSON");
#endif
    }
    std::ifstream in(path);
    return Plan::read(in);
}

static void self_test() {
    auto invalid = [](auto f) {
        try { f(); }
        catch (const std::invalid_argument&) { return; }
        throw std::logic_error("invalid row handoff accepted");
    };
    RowSlots slots({4, 4});
    std::istringstream a("abcd"), b("efgh"), c("ijkl");
    slots.begin(0);
    slots.store(0, 4, 1, a);
    invalid([&]{ slots.store(1, 4, 2, b); });
    slots.begin(1);
    invalid([&]{ slots.store(0, 4, 2, b); });
    invalid([&]{ (void)slots.load(0, 0, 2); });
    require(slots.load(0, 0, 4)[2] == 'c', "last read");
    slots.store(1, 4, 2, b);
    slots.begin(2);
    invalid([&]{ (void)slots.load(0, 0, 4); });
    slots.store(0, 4, 3, c);
    slots.begin(3);
    invalid([&]{ (void)slots.load(0, 0, 4); });
    auto& last = slots.load(0, 2, 4);
    require(last[0] == 'i' && slots.peakBytes() == 8 && slots.allocatedBytes() == 8,
            "row slot reuse");
    std::ostringstream result;
    RowCollector sink(3, 2, result);
    invalid([&]{ sink.append(1, 2, 2, last); });
    invalid([&]{ sink.append(0, 2, 1, last); });
    sink.append(0, 2, 2, last);
    invalid([&]{ sink.finish(); });
    sink.append(2, 1, 2, last);
    sink.finish();
    require(result.str() == "ijklij", "logical tail crop");
    slots.finish(4);
    // Binding numbers need not be in source-column order.
    const std::string text = "input 0 bf16 0 2 3 3 0\ninput 1 i8 1 0 1 1 1\n"
                             "input 2 bf16 0 0 3 2 0\noutput 0 bf16 3 4\n";
    std::istringstream in(text);
    auto p = Plan::read(in);
    std::stringstream copy;
    p.write(copy);
    Matrix m(Plan::read(copy), 5, 4);
    require(m.count() == 2 && m.live(0) == 3 && m.live(1) == 2, "incorrect row split");
    Bytes data{1,2,3,4,5,6,7,8, 9,10,11,12,13,14,15,16};
    require(m.bind(p.inputs.at(0), data, 2) ==
            Bytes{5,6,7,8,0,0, 13,14,15,16,0,0, 0,0,0,0,0,0}, "padding mismatch");
    require(m.bind(p.inputs.at(2), data, 2) ==
            Bytes{1,2,3,4, 9,10,11,12, 0,0,0,0}, "leading columns mismatch");
    require(Matrix(p, 6, 4).live(1) == 3 && Matrix(p, 1, 4).live(0) == 1,
            "full and short stripes mismatch");
#ifdef FTLPU_ROW_STRIPE_LLVM_JSON
    auto doc = llvm::json::parse(R"({
        "input_sources": [
         {"binding_index":0, "logical_argument":0, "shape":[3,3], "dtype":"bf16",
          "source_offset":2, "source_contiguous":false, "column_view":"/columns@0:4,2,3"},
         {"binding_index":1, "logical_argument":0, "shape":[3,2], "dtype":"bf16",
          "source_offset":0, "source_contiguous":false, "column_view":"/columns@0:4,0,2"}],
        "final_output_sources":[{"index":0,"dtype":"bf16","shape":[3,4]}]})");
    if (!doc) throw std::runtime_error(llvm::toString(doc.takeError()));
    auto& graph = *doc->getAsObject();
    const auto typed = ColumnSchema::Typed;
    auto& entry = *(*graph.getArray("input_sources"))[0].getAsObject();
    require(read_bindings(graph, typed).width == 4, "column view mismatch");
    auto invalidView = [&]() {
        try { (void)read_bindings(graph, typed); }
        catch (const std::runtime_error&) { return; }
        throw std::logic_error("invalid column view accepted");
    };
    entry["column_view"] = "/columns@0:4,2,3/indices@2:0,1,9";
    require(read_bindings(graph, typed).width == 4, "identity row slice rejected");
    entry["column_view"] = "/columns@0:4,0,5/columns@0:5,2,3/indices@2:0,1,9";
    require(read_bindings(graph, typed).width == 4, "whole-width expansion rejected");
    for (const auto* view : {"/columns@0:4,0,6/columns@0:6,2,3", "/columns@0:4,0,5/columns@0:5,1,3",
                             "/columns@0:4,1,5/columns@0:5,2,3", "/columns@0:4,0,5/columns@1:5,1,3",
                             "/columns@0:4,2,3/indices@2:0,1,8", "/columns@0:4,2,3/indices@2:0,2,9",
                             "/columns@0:4,2,3/indices@2:1,1,9", "/columns@0:4,2,3/indices@0:0,1,9",
                             "/columns@0:4,2,3/indices@2:0,1,9:5,1,2", "/columns@1:4,1,3", "/columns@0:5,2,3", "/columns@0:4,3,3",
                             "/columns@0:4,2,2", "/columns@0:4,2,3/gather", ""}) {
        entry["column_view"] = std::string(view);
        invalidView();
    }
    entry["column_view"] = "/columns@0:4,2,3";
    entry["panel_sources"] = true;
    invalidView();
    entry.erase("panel_sources");
    entry.erase("column_view");
    invalidView();
    require(read_bindings(graph, ColumnSchema::LegacyAllowed).width == 4,
            "legacy binding rejected");
#endif
    auto rejects = [](const std::string& t) {
        std::istringstream bad(t);
        try { (void)Plan::read(bad); }
        catch (const std::runtime_error&) { return; }
        throw std::logic_error("invalid plan accepted");
    };
    rejects(text + "input 0 bf16 0 2 3 3 0\n");
    rejects(text + "output 1 bf16 3 4\n");
    for (auto invalid : {"0 1 3 3 0", "0 3 3 3 0", "0 2 2 3 0", "0 2 3 3 1", "0 -1 3 3 0"}) {
        auto edited = text;
        rejects(edited.replace(edited.find("0 2 3 3 0"), 9, invalid));
    }
}

int main(int argc, char** argv) try {
    const std::string_view op = argc > 1 ? argv[1] : "";
    if (argc == 1) {
        self_test();
        std::cout << "row stripe I/O checks passed\n";
        return 0;
    }
    if (op == "export" && argc == 4) {
        auto plan = read_plan(argv[2]);
        auto out = create(argv[3]);
        plan.write(out);
        out.close();
        return 0;
    }
    if (op == "pack" && argc >= 8 && argc <= 10) {
        Matrix m(read_plan(argv[2]), number(argv[4]), number(argv[5]));
        const auto first = argc >= 9 ? number(argv[8]) : 0;
        require(first < m.count(), "first stripe out of bounds");
        const auto count = argc == 10 ? number(argv[9]) : m.count() - first;
        pack(m, argv[3], argv[6], argv[7], first, count);
        std::cout << "stripes=" << m.count() << " first=" << first << " packed=" << count
                  << " last_live=" << m.live(first + count - 1) << '\n';
        return 0;
    }
    if (op == "join" && argc == 7) {
        Matrix m(read_plan(argv[2]), number(argv[3]), number(argv[4]));
        join(m, argv[5], argv[6]);
        std::cout << "rows=" << m.tokens << " width=" << m.plan.width << '\n';
        return 0;
    }
    throw std::runtime_error(
        "usage: row_stripe_io_test export GRAPH.json PLAN.tsv\n"
        "       row_stripe_io_test pack PLAN INPUTS.TXT ROWS WIDTH HIDDEN.BF16 DIR [FIRST [COUNT]]\n"
        "       row_stripe_io_test join PLAN ROWS WIDTH DIR OUTPUT.BF16");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
