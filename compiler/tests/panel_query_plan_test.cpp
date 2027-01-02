// Small geometry-only tests. Compiler replay checks the actual banks, ports
// and command images; satisfying a capacity bound is not that proof.
#include "ftlpu/compiler/Dialect/Plan/Analysis/panel_query_plan.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/projected_attention_program.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/row_image.hpp"
#include <cstdlib>
#include <iostream>

namespace {
struct Geometry {
    int bytes_per_word=320, words_per_bank=2048, sram_depth_rows=2048;
    int hemispheres=2, mxms_per_hemisphere=2, slices_per_hemisphere=44, banks_per_slice=2;
    int mxm_rows=320, vxm_alus=16, streams_per_direction=32;
    int mxm_weight_buffers=2, sxm_imem_depth=2048;
    int common_barrier_capacity=1, common_barrier_encoding_version=1;
    const Geometry &memory() const { return *this; }
    const Geometry &throughput() const { return *this; }
    const Geometry &streams() const { return *this; }
    const Geometry &icu_memory() const { return *this; }
};
void require(bool ok,const char *what) {
    if(!ok) { std::cerr<<what<<'\n';std::exit(EXIT_FAILURE); }
}
}

static void checkRowProgram() {
    using namespace ftlpu::compiler::plan;
    using G=ProjectedAttentionProgram;
    auto g=G::make(14896,56,128,320,3840);
    require(g.tasks.size()==47*4+4*56,"row and head count");
    require(g.storage.peak<4LL*14896*56*128*2,"retained lifetime");
    require(g.storage.peak<=g.storage.allocated,"slot budget");
    auto rejects=[&](auto bad) {
        try {bad();} catch(const std::invalid_argument &) {return;}
        throw std::runtime_error("bad row graph accepted");
    };
    auto tail=G::make(7,3,2,2,4);
    const auto all=G::withinBudget(14896,56,128,320,3840,1LL<<30,true);
    require(all.wave==4 && all.tasks.size()==g.tasks.size(),"bounded head-major layout");
    require(all.storage.allocated>g.storage.allocated,"resident session lifetime not charged");
    auto low=G::withinBudget(14896,56,128,320,3840,g.storage.allocated,true);
    require(low.storage.allocated<=g.storage.allocated && low.wave<4,"old storage guard");
    require(G::withinBudget(14896,56,128,320,3840,1LL<<30,false).wave==1,
            "unsupported session changed ordering");
    rejects([&]{(void)G::withinBudget(7,3,2,2,4,1,true);});
    auto pair=G::make(19,3,2,2,4,2);
    pair.verify();
    rejects([&]{auto bad=pair;bad.wave=1;bad.verify();});
    rejects([&]{auto bad=pair;bad.wave=0;bad.verify();});
    rejects([&]{(void)G::make(7,3,2,2,4,3);});
    for(auto &i:all.tasks) if(i.kind==G::Context) {
        require(i.links.size()==94+(i.rows+319)/320,"head-major lost operands");
        require(i.links.back().to.offset+i.links.back().rows*128==14896*128,"KV tail");
    }
    rejects([&]{auto bad=tail;bad.storage.peak++;bad.verify();});
    rejects([&]{auto bad=tail;bad.storage.allocated--;bad.verify();});
    rejects([&]{auto bad=tail;bad.storage.bytes.push_back(8);bad.storage.allocated+=8;bad.verify();});
    std::vector<char> src(24),dst(8);
    for(int i=0;i<24;++i)src[i]=char(i);
    RowLink view{0,0,2,2,{2,6},{0,2}};
    RowImage::copy(view,1,2,src,dst);
    require(dst==std::vector<char>{4,5,6,7,16,17,18,19},"strided head image");
    rejects([&]{RowImage::copy(view,0,2,src,dst);});
    rejects([&]{RowImage::copy(view,1,0,src,dst);});
    rejects([&]{RowImage::copy(view,1,2,src,src);});
    rejects([&]{RowImage::copy(view,1,2,dst,src);});
    auto context=std::find_if(tail.tasks.begin(),tail.tasks.end(),
        [](auto &t){return t.kind==G::Context && t.row>0;});
    require(context!=tail.tasks.end() && context->rows==3 && context->links.size()==10,
            "query tail retains both full KV domains");
    const auto index=context-tail.tasks.begin();
    auto fault=[&](auto edit) {
        auto b=tail;
        edit(b,b.tasks.at(index));
        rejects([&]{b.verify();});
    };
    fault([](auto &,auto &t){t.links.pop_back();});
    fault([](auto &,auto &t){t.links[0].from.offset+=2;});
    fault([](auto &,auto &t){t.links[2].to.pitch+=1;});
    fault([](auto &,auto &t){t.links[2].producer=t.links[3].producer;});
    fault([](auto &p,auto &t){t.lifetime.slot=p.tasks[0].lifetime.slot;});
    fault([](auto &p,auto &){--p.tasks.front().lifetime.last;});
    fault([](auto &p,auto &){p.tasks.back().links[1].to.offset=0;});
    rejects([]{G::make(10,4,16,3,5);});
    rejects([]{G::make(2147483648LL,65536,65536,320,320);});
    rejects([]{G::make(65536,65536,32,1,2);});
    require(G::make(3,2,8,4,4).tasks.size()==6,"one stripe");
    require(!RowView{6,8}.contains(2,4,32),"straddles a row");
    require(!RowView{1,8}.contains(9223372036854775807LL,2,128),"large stride");
}

int main() {
    checkRowProgram();
    using namespace ftlpu::compiler::plan;
    Geometry g;
    require(panelQueryWords(g,14896,128)==12,"three waves share resident operands");
    require(panelQueryWords(g,14896,128,true)==24,"one-sided and folded working set");
    require(canRetainScoreWord(g,14896,128,7680,true) &&
            !canRetainScoreWord(g,14896,128,8000,true),"folded VXM admission");
    require(panelQueryWords(g,14896,161,true)==panelQueryWords(g,14896,161),"wide lane restriction");
    require(canRetainScoreWord(g,14896,128,3840),"neighbor generation fits");
    require(!canRetainScoreWord(g,14896,128,4480),"neighbor generation too large");
    require(!canRetainScoreWord(g,14896,128,320),"one query word has no successor");
    g.sxm_imem_depth=384;
    require(panelQueryWords(g,14896,128)==4,"capture budget");
    g=Geometry{};
    g.mxm_weight_buffers=1;
    require(panelQueryWords(g,14896,128)==4,"single weight bank");
    g=Geometry{};
    require(panelQueryWords(g,320,128)==1,"one key panel");
    require(panelQueryWords(g,321,128)==4,"second key panel");
    require(panelQueryWords(g,22528,128)==4 && panelQueryWords(g,22529,128)==1,"key capacity");
    require(panelQueryWords(g,14896,321)==1 && panelQueryWords(g,14896,0)==1,"feature capacity");
    g.mxms_per_hemisphere=1;
    require(panelQueryWords(g,14896,128)==2,"MXM count");
    g.streams_per_direction=16;
    require(panelQueryWords(g,14896,128)==1,"SR count");
    g=Geometry{};
    g.common_barrier_capacity=0;
    require(panelQueryWords(g,14896,128)==1,"missing barrier");
    g=Geometry{};
    g.sram_depth_rows=1024;
    require(panelQueryWords(g,14896,128)==1,"shallow SRAM");
    g=Geometry{};
    g.words_per_bank=g.sram_depth_rows=32768;
    const auto keys=ftlpu::kVxmProgramMaxRuns/(7*4)*g.bytes_per_word;
    require(panelQueryWords(g,keys,128)==4 && panelQueryWords(g,keys+1,128)==3,
            "unfolded column capacity");
    std::cout<<"panel query limits passed\n";
}
