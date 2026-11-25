#include "ftlpu/software/runtime/row_table_input.hpp"
#include <bit>
#include <iostream>
#include <limits>
using namespace ftlpu::software::runtime;
static std::vector<std::uint8_t> encode(std::initializer_list<float> v){
    std::vector<std::uint8_t> b;for(auto x:v){auto w=std::bit_cast<std::uint32_t>(x);for(int i=0;i<4;++i)b.push_back(std::uint8_t(w>>(8*i)));}return b;
}
int main() try {
    if(resolve_fp32_table_indices(encode({32,34,-1}),32,35,2)!=std::vector<std::uint64_t>{32,34})throw std::runtime_error("wrong indices");
    if(!resolve_fp32_table_indices(encode({-1,-1}),32,32,0).empty())throw std::runtime_error("padding is not empty");
    if(resolve_fp32_table_indices(encode({16777216}),0,16777217,1).at(0)!=16777216)throw std::runtime_error("integer limit");
    unsigned rejected=0;
    for(auto b:{encode({32,32}),encode({34,32}),encode({-1,32}),encode({31,33}),encode({32,35}),encode({32.5f,33}),encode({-2,32}),encode({std::numeric_limits<float>::quiet_NaN(),32}),encode({std::numeric_limits<float>::infinity(),32}),encode({32,-1})}) {
        try{(void)resolve_fp32_table_indices(b,32,35,2);}catch(const std::invalid_argument&){++rejected;}
    }
    if(rejected!=10)throw std::runtime_error("invalid address accepted");
    try{(void)resolve_fp32_table_indices(std::vector<std::uint8_t>{0},0,1,0);throw std::runtime_error("partial word accepted");}catch(const std::invalid_argument&){}
    std::cout<<"device FP32 address metadata checks passed\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
