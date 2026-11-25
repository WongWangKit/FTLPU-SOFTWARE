#include "ftlpu/software/runtime/engram_hash.hpp"
#include <iostream>

using namespace ftlpu::software::runtime;
static void check(bool condition) { if (!condition) throw std::runtime_error("Engram hash test failed"); }
template<class F> static void fails(F f) { bool raised=false; try { f(); } catch(const std::exception&) { raised=true; } check(raised); }
int main() try {
    EngramHashConfig c{{2,0,1,3,0},4,1,2,{3,5,7,9},{11,13,17,19,23,29}};
    EngramHashState state(c);
    const std::vector<std::int64_t> tokens{2,3,4,0};
    auto rows=state.append(tokens);
    check(rows.size()==24 && rows[0]==3 && rows[1]==14 && rows[2]==27);
    state.reset();
    const std::vector<std::uint8_t> mask{1,0,1,1};
    auto masked=state.append(tokens,mask);
    // A DEAD position hashes all pad IDs; it also blocks older context.
    check(masked[6]==0 && masked[7]==11 && masked[8]==24);
    check(masked[12]==0 && masked[13]==11);
    const auto before=state.history();
    fails([&] { const std::vector<std::int64_t> invalid{0,999}; state.append(invalid); });
    check(state.history()==before && state.position()==4);
    fails([&] { state.append(tokens,std::span(mask).first(2)); });
    const std::vector<std::uint64_t> index{0,8,0};
    auto requests=make_table_row_requests(index,9,4096,512,512);
    check(requests[1].address==8192 && requests[2].address==4096);
    fails([&] { make_table_row_requests(index,8,4096,512,512); });
    fails([&] { make_table_row_requests(index,9,UINT64_MAX-255,512,512); });
    c.multipliers[0]=2; fails([&] { EngramHashState bad(c); });
    std::cout<<"Engram hash and row address tests passed\n";
    return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
