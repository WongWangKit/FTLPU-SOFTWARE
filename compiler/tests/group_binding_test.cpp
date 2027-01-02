#include "../src/Dialect/Schedule/Transforms/GroupBinding.hpp"
#include <cstdlib>

namespace {
using namespace ftlpu;
using namespace ftlpu::compiler::schedule::groups;

// A single input crosses seven groups to return a BF16 result on W.E0.
// A matrix load is injecting toward the outside on the same SR.
Calendar example(Time load, unsigned byte, bool longRelay) {
    Calendar c;
    VxmCommand command;
    auto &v=command.columns.emplace().columns[0];
    v.active=v.emit=true;
    v.op=rtl::VxmOperation::Negate;
    v.lhs={VxmColumnSource::Stream,0,rtl::Format::Bf16};
    v.output=rtl::Format::Bf16;
    v.issue=10;
    c.frames.push_back({100,command});
    for (unsigned b=0;b<2;++b) {
        c.mem.push_back({108,1,0,b,0,32+b,true,1});
        c.mem.push_back({114,1,1,12+b,0,b,false,4});
    }
    c.mem.push_back({load,8,1,0,0,byte,true,1,longRelay});
    c.schedule();
    return c;
}

void reject(Time load, bool longRelay) {
    try {
        example(load,0,longRelay);
    } catch (const std::invalid_argument &e) {
        if (std::string(e.what()).find("passive output")!=std::string::npos) return;
    }
    std::abort();
}
// A transpose feeds one BF16 pair without a MEM read. Its nominal
// three rows are followed by the unused suffix of the physical word.
void directFifo(unsigned fault) {
    Calendar c;
    VxmCommand cmd;
    cmd.resident.count=3;
    auto &v=cmd.columns.emplace().columns[0];
    v.active=v.emit=true;
    v.op=rtl::VxmOperation::Negate;
    v.lhs={VxmColumnSource::Stream,0,rtl::Format::Bf16};
    v.output=rtl::Format::Bf16;
    v.issue=10;
    c.frames.push_back({100,cmd});
    for (unsigned b=0;b<2;++b) {
        c.mem.push_back({114,3,1,12+b,0,b,false,4});
        if (fault==1 && b) continue;
        if (fault==5 && b) c.mem.push_back({108,3,0,b,0,32+b,true,1});
        else c.fifoInput(0,32+b,109+(fault==2),3+(fault==3),hw::kPhysicalVectorBytes);
    }
    if (fault==4) c.mem.push_back({114,1,0,1,0,32,true,1});
    try {
        c.schedule();
    } catch (const std::invalid_argument &) {
        if (fault) return;
        throw;
    }
    if (fault) std::abort();
    const auto &f=c.frames.front();
    const auto &p=*f.cmd.groups->wave;
    unsigned reads=0;
    for (unsigned i=0;i<24;++i) {
        const auto &slot=p.slots[i];
        if (!slot.active || !slot.lhs.stream()) continue;
        if (f.start+p.sample(i,slot.lhs)!=109) std::abort();
        ++reads;
    }
    if (reads!=1 || c.mem[1].at!=109 || c.mem[3].at!=109) std::abort();
}
} // namespace

int main() {
    for (unsigned fault=0;fault<6;++fault) directFifo(fault);
    const auto free=example(116,2,true);
    const auto shared=example(116,0,true);
    if (free.mem[1].edge()+1<116 || shared.mem[1].edge()+1>=116 ||
        shared.mem.back().at!=116 || shared.frames.front().start>=free.frames.front().start)
        std::abort();
    reject(111,false);
    // SL0 has enough separation, but later SLs would still collide.
    example(103,0,false);
    reject(103,true);
}
