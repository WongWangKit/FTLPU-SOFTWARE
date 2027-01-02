#pragma once
#include "ftlpu/vxm/program.hpp"
#include <map>
#include <string>
#include <tuple>
#include <algorithm>

namespace ftlpu::compiler::schedule::groups {
using Time=std::int64_t;
using Port=std::tuple<bool,unsigned,unsigned>; // read, hemisphere, byte
struct Access {
    Time at, duration;
    unsigned side, slice, bank, stream;
    bool read;
    Time latency;
    bool longRelay{};
    unsigned owner{};
    Time offset{};
    // A direct FIFO return occupies the input port for duration cycles,
    // of which fifoRows are consumed. It has no MEM queue or movable launch.
    Time fifoRows{};
    // For delay3 the read progresses by three cycles per SL, whereas
    // the returning vector result advances by one.
    Time injectionEnd() const {
        return at+duration+(longRelay ? 2*Time(hw::kTileRows-1) : 0);
    }
    Time edge() const { return at+(read?latency:-latency); }
};
struct Frame {
    Time start;
    VxmCommand cmd;
    Time duration{}, delta{};
};

// Keep the bound planar ports, then place operations independently on the
// 16 basic and eight function slots. The group route determines MEM skew.
inline VxmWave place(const VxmColumnProgram &graph,unsigned n) {
    using Src=VxmColumnSource;
    using Op=rtl::VxmOperation;
    using S=WaveSource;
    VxmWave p;
    std::array<unsigned,16> slot{};
    unsigned taps[8]{}, written[8]{};
    std::array<bool,16> drop{};
    // A bypass used solely to return an unmodified first operand may
    // travel on the original-value field of its own chain. Check the
    // whole path, including rounding and consumers, before eliminating it.
    std::array<int,16> original;
    original.fill(-1);
    for (unsigned j=0;j<16;++j) {
        auto &b=graph.columns[j];
        if (!b.active || b.op!=Op::Bypass || b.emit || b.lhs.source!=Src::Stream ||
            b.output!=rtl::Format::Fp32) continue;
        unsigned uses=0,match=16;
        for (unsigned k=0;k<16;++k) {
            auto &c=graph.columns[k];
            for (auto a:{c.lhs,c.rhs}) uses+=a.source==Src::Column && a.index==j;
            if (c.lhs.source!=Src::Column || c.lhs.index!=j || c.rhs.source!=Src::Column ||
                c.rhs.index==j) continue;
            auto root=c.rhs;
            while (root.source==Src::Column) root=graph.columns[root.index].lhs;
            if (root.source==Src::Stream && root.index==b.lhs.index && root.format==b.lhs.format)
                match=k;
        }
        if (uses==1 && match<16) {drop[j]=true; original[match]=j;}
    }
    auto visit=[&](auto fn) {
        for (unsigned r=0;r<16;++r) {
            unsigned j=(graph.first_column+r)%16;
            if (graph.columns[j].active && !drop[j]) fn(j,graph.columns[j]);
        }
    };
    visit([&](unsigned j,const VxmColumn &c) {
        auto arg=[&](VxmColumnInput a)->WaveInput {
            switch(a.source) {
            case Src::Stream: return {a.format==rtl::Format::Fp32?S::Fp32:S::Bf16,
                                      a.index+(a.index>=8?16u:0u)};
            case Src::Column: return {S::Result,a.index==j?24u:slot[a.index]};
            case Src::Immediate: return {S::Literal,0,a.bits};
            default: return {};
            }
        };
        WaveSlot v;
        v.active=true;
        bool special=c.op>=Op::Special0;
        v.opcode=special?6+vxm_column_lut(j,c):unsigned(c.op);
        v.lhs=arg(c.lhs);
        v.rhs=arg(c.rhs);
        if (original[j]>=0) v.lhs={S::Original,v.rhs.index};
        v.bf16=c.output==rtl::Format::Bf16;
        v.emit=c.emit;
        if (v.emit) v.destination=c.output_pair+(c.output_pair>=4?0u:8u);
        unsigned in=0,out=v.emit?(v.bf16?1:2):0;
        for (auto a:{&v.lhs,&v.rhs})
            if (a->stream() && (a==&v.lhs || *a!=v.lhs)) in+=a->kind==S::Fp32?2:1;
        int best=100000;
        unsigned idx=24;
        for (unsigned i=special?16:0;i<(special?24u:16u);++i) {
            unsigned g=p.group(i);
            if (p.slots[i].active || taps[g]+in>4 || written[g]+out>2) continue;
            int cost=0;
            for (auto a:{v.lhs,v.rhs}) {
                if (a.stream()) cost+=2*p.distance(a.index/16,i);
                if (a.link() && a.index<24) {
                    cost+=5*p.hops(a.index,i);
                    // A carried original makes this a two-value link.
                    // Prefer local taps to keep the other end free.
                    if (std::any_of(drop.begin(),drop.end(),[](bool x){ return x; }) &&
                        p.group(a.index)!=g) cost+=3;
                }
            }
            if (v.emit) cost+=2*p.distance(v.destination/8,i);
            if (cost<best) {best=cost; idx=i;}
        }
        if (idx==24) throw std::invalid_argument("NVX3 cannot place independent operand taps");
        if (v.rhs.index==24 && v.rhs.link()) v.rhs.index=idx;
        taps[p.group(idx)]+=in;
        written[p.group(idx)]+=out;
        slot[j]=idx;
        p.slots[idx]=v;
    });
    // Launch roots near their existing MEM windows. Align independent
    // fan-in roots by shifting their read, never by a FIFO at the adder.
    visit([&](unsigned j,const VxmColumn &c) {
        auto i=slot[j];
        auto &v=p.slots[i];
        unsigned edge=0,external=0;
        for (auto a:{v.lhs,v.rhs}) {
            if (a.link() && a.index!=i) edge=std::max(edge,p.slots[a.index].retire()+p.hops(a.index,i));
            if (a.stream()) external=std::max(external,c.issue+p.distance(a.index/16,i));
        }
        v.issue=edge?edge:external;
        if (n>1 && edge) for (auto a:{v.lhs,v.rhs}) if (a.link() && a.index!=i) {
            auto &src=p.slots[a.index];
            auto arrival=src.retire()+p.hops(a.index,i);
            if (arrival<edge && !src.lhs.link() && !src.rhs.link()) src.issue+=edge-arrival;
        }
    });
    return p;
}

struct Calendar {
    std::vector<Access> mem;
    std::vector<Frame> frames;
    using Index=std::map<Time,unsigned>;
    std::map<Port,Index> ports;
    std::map<std::tuple<unsigned,unsigned,unsigned>,Index> queues;
    // Queue idle time covers a complete refill. The eight-cycle admission
    // lookahead is concurrent with issue. Check the actual raw macro
    // decoder separately during --verify-icu-issues.
    static constexpr Time refill=hw::kIcuFetchLatencyCycles+
        hw::kIcuMacroReservoirWords*hw::kIcuMacroImemRequestInitiationIntervalCycles;
    void fifoInput(unsigned side,unsigned stream,Time arrival,Time rows,Time width) {
        if (side>=2 || stream<32 || stream>=64 || rows<=0 || rows>width || arrival<0)
            throw std::invalid_argument("NVX3 invalid direct FIFO input");
        Access a{arrival,width,side,0,0,stream,true,0};
        a.fifoRows=rows;
        mem.push_back(a);
    }

    void bind(unsigned id,Frame &f) {
        const auto count=f.cmd.resident.count;
        if (f.cmd.resident.interval!=1 || !f.cmd.columns)
            throw std::invalid_argument("NVX3 requires one pipelined wave per frame");
        auto p=place(*f.cmd.columns,count);
        Time first=1024;
        for (unsigned i=0;i<24;++i) {
            auto &v=p.slots[i];
            for (auto a:{v.lhs,v.rhs}) if (a.stream()) first=std::min<Time>(first,p.sample(i,a));
        }
        // Acceptance is independent of the first MEM beat. Use available
        // controller slack to shorten the command reservation.
        Time shift=first-4;
        for (auto &v:p.slots) if (v.active) v.issue-=shift;
        p.validate(count,1);
        f.duration=p.last(count,1)+hw::kTileRows+1;
        f.delta=shift;
        auto assign=[&](bool read,unsigned pair,unsigned width,Time prev,Time next,Time rows) {
            bool fifo=false;
            for (unsigned b=0;b<width;++b) {
                const Port key{read,read?pair/16:pair/8,
                               (read?32u:0u)+2*(pair%(read?16u:8u))+b};
                const auto port=ports.find(key);
                if (port==ports.end()) throw std::invalid_argument("NVX3 unbound stream port");
                const auto &accesses=port->second;
                for (Time r=0;r<rows;) {
                    auto pos=accesses.find(f.start+prev+r);
                    if (pos==accesses.end()) throw std::invalid_argument("NVX3 unbound stream byte");
                    auto &m=mem[pos->second];
                    if (b==0 && !r) fifo=m.fifoRows!=0;
                    if (fifo!=(m.fifoRows!=0)) throw std::invalid_argument("NVX3 split FIFO port");
                    if (m.fifoRows) {
                        if (m.owner || r || !read || width!=2 || m.fifoRows!=rows)
                            throw std::invalid_argument("NVX3 mismatched FIFO return");
                        m.owner=id;
                        m.offset=next-prev;
                        break;
                    }
                    if (m.owner || r+m.duration>rows) throw std::invalid_argument("NVX3 overlapping MEM domain");
                    m.owner=id;
                    m.offset=next-prev;
                    r+=m.duration;
                }
            }
        };
        for (unsigned i=0;i<24;++i) {
            auto &v=p.slots[i];
            if (!v.active) continue;
            for (auto a:{&v.lhs,&v.rhs}) if (a->stream() && (a==&v.lhs || *a!=v.lhs)) {
                unsigned pair=a->index%16;
                auto &cols=f.cmd.columns->columns;
                auto it=std::find_if(cols.begin(),cols.end(),[&](const VxmColumn &c) {
                    return (c.lhs.source==VxmColumnSource::Stream && c.lhs.index==pair) ||
                           (c.rhs.source==VxmColumnSource::Stream && c.rhs.index==pair);
                });
                if (it==cols.end()) throw std::invalid_argument("NVX3 missing read binding");
                assign(true,a->index,a->kind==WaveSource::Fp32?4:2,it->issue-1,p.sample(i,*a),count);
            }
            if (v.emit) {
                auto &cols=f.cmd.columns->columns;
                auto it=std::find_if(cols.begin(),cols.end(),[&](const VxmColumn &c){
                    return c.emit && c.output_pair==v.destination%8;
                });
                if (it==cols.end()) throw std::invalid_argument("NVX3 missing write binding");
                unsigned tail=v.feedback(i)?count-1:0;
                assign(false,v.destination,v.bf16?2:4,vxm_column_result(*it)+tail,p.output(i)+tail,count-tail);
            }
        }
        f.cmd.columns.reset();
        f.cmd.resident.output_each=false;
        f.cmd.groups.emplace().wave=p;
    }
    // Independent pointwise trains on opposite inputs may share one
    // reservation. Check every affected MEM queue and external SR, then
    // give the second result a distinct pair on its original hemisphere.
    // Leave unrelated frames and their addresses untouched.
    void combine() {
        std::vector<std::vector<unsigned>> byFrame(frames.size()+1);
        for (unsigned i=0;i<mem.size();++i)
            if (mem[i].owner) byFrame[mem[i].owner].push_back(i);
        auto independent=[](const VxmWave &p) {
            unsigned emits=0, functions=0;
            for (unsigned i=0;i<24;++i) {
                const auto &c=p.slots[i];
                if (c.feedback(i) || (c.emit && !c.bf16)) return false;
                emits+=c.emit;
                functions+=i>=16 && c.active;
            }
            return emits==1 && functions>0;
        };
        for (unsigned k=1;k<frames.size();++k) {
            auto &a=frames[k-1], &b=frames[k];
            const auto n=a.cmd.resident.count;
            if (!a.duration || n!=b.cmd.resident.count || n<2 ||
                b.start-a.start>a.duration+b.duration) continue;
            auto merged=*a.cmd.groups->wave;
            const auto &other=*b.cmd.groups->wave;
            if (!independent(merged) || !independent(other)) continue;
            unsigned outputs=0, inputs=0;
            bool fits=true;
            for (unsigned i=0;i<24;++i) {
                const auto &v=merged.slots[i];
                if (v.active && other.slots[i].active) fits=false;
                if (v.emit) outputs|=1u<<v.destination;
                for (auto arg:{v.lhs,v.rhs}) if (arg.stream()) inputs|=1u<<(arg.index/16);
            }
            if (!fits) continue;
            unsigned dst=0;
            for (unsigned i=0;i<24;++i) if (other.slots[i].active) {
                auto &v=merged.slots[i]=other.slots[i];
                for (auto arg:{v.lhs,v.rhs}) if (arg.stream() && (inputs>>(arg.index/16)&1)) fits=false;
                if (v.emit) {
                    dst=v.destination;
                    if ((outputs>>dst)&1) dst^=1;
                    v.destination=dst;
                }
            }
            if (!fits) continue;
            const auto advance=b.start-a.start;
            const Time duration=merged.last(n,1)+hw::kTileRows+1;
            if (duration>a.duration+advance) continue;
            // The second chain may advance only over a completely idle
            // part of every participating bank. No later-defined input,
            // overwritten value, or other live SR driver may be crossed.
            for (auto i:byFrame[k+1]) {
                auto &m=mem[i];
                if (m.fifoRows) { fits=false; break; }
                auto &q=queues.at({m.side,m.slice,m.bank});
                auto before=q.lower_bound(m.at-b.delta-m.offset);
                if (before!=q.begin()) {
                    auto &prior=mem[std::prev(before)->second];
                    if (prior.at+prior.duration+refill>m.at-advance) fits=false;
                }
                if (!fits) break;
                unsigned stream=m.read?m.stream:2*(dst%8)+m.stream%2;
                if (!m.read) {
                    for (auto [_,j]:ports[{true,m.side,stream}]) {
                        const auto &r=mem[j];
                        if (r.latency>=m.latency) continue;
                        auto crossing=m.edge()-advance+r.latency;
                        if (crossing<r.injectionEnd() && r.at<crossing+m.duration) fits=false;
                    }
                }
                for (auto &[edge,j]:ports[{m.read,m.side,stream}]) {
                    auto &x=mem[j];
                    if (x.owner==k+1) continue;
                    if (x.edge()<m.edge()-advance+m.duration && m.edge()-advance<x.edge()+x.duration)
                        fits=false;
                }
            }
            if (!fits) continue;
            merged.validate(n,1);
            for (auto i:byFrame[k+1]) {
                auto &m=mem[i];
                m.at-=advance;
                if (!m.read) m.stream=2*(dst%8)+m.stream%2;
            }
            a.cmd.groups->wave=merged;
            a.duration=duration;
            b.duration=0;
        }
    }
    void schedule() {
        for (unsigned i=0;i<mem.size();++i) {
            auto &m=mem[i];
            if (!m.fifoRows) queues[{m.side,m.slice,m.bank}][m.at]=i;
            auto &q=ports[{m.read,m.side,m.stream}];
            auto at=q.find(m.edge());
            if (at!=q.end() && (m.fifoRows || mem[at->second].fifoRows))
                throw std::invalid_argument("NVX3 duplicate FIFO driver");
            q[m.edge()]=i;
        }
        struct Edge {unsigned a,b; Time lag;};
        std::vector<Edge> edges;
        for (unsigned i=0;i<frames.size();++i) {
            auto &f=frames[i];
            bind(i+1,f);
            if (i) edges.push_back({i,i+1,frames[i-1].start+frames[i-1].duration-f.start});
        }
        // Both bounds pin the command to the already scheduled FIFO beat.
        for (const auto &m:mem) if (m.fifoRows) {
            if (!m.owner) throw std::invalid_argument("NVX3 unused FIFO return");
            edges.push_back({0,m.owner,-m.offset});
            edges.push_back({m.owner,0,m.offset});
        }
        auto constraints=[&](auto &lists,Time margin) {
            for (auto &[key,q]:lists) {
                for (auto j=q.begin();j!=q.end();++j) {
                    if (j==q.begin()) continue;
                    auto k=std::prev(j);
                    auto &a=mem[k->second], &b=mem[j->second];
                    if (!a.owner && !b.owner) continue;
                    Time slack=j->first-k->first-a.duration;
                    if (slack<0 && (a.fifoRows || b.fifoRows))
                        throw std::invalid_argument("NVX3 overlapping FIFO return");
                    auto lag=a.offset-b.offset-std::max<Time>(0,slack-margin);
                    edges.push_back({a.owner,b.owner,lag});
                }
            }
        };
        constraints(queues,refill);
        constraints(ports,0);

        // A passive VXM result visits all intermediate MEM columns up to
        // its consuming write. An outward MEM read can inject on the same
        // byte at an earlier column. Compare both at the injection edge,
        // including the last SL of a three-cycle relay train.
        for (auto &w:mem) if (w.owner && !w.read) {
            auto it=ports.find({true,w.side,w.stream});
            if (it==ports.end()) continue;
            for (auto [_,j]:it->second) {
                const auto &r=mem[j];
                if (r.latency>=w.latency) continue;
                auto crossing=w.edge()+r.latency;
                auto tail=r.injectionEnd();
                if (crossing+w.duration<=r.at)
                    edges.push_back({w.owner,0,crossing+w.duration+w.offset-r.at});
                else if (crossing>=tail)
                    edges.push_back({0,w.owner,tail-crossing-w.offset});
                else throw std::invalid_argument("NVX3 overlapping passive output and MEM injection");
            }
        }

        // Longest paths with the non-vector domains fixed at zero.
        // Propagate latest bounds first, then stay near the original
        // placement wherever both the MEM and command calendars permit.
        std::vector<Time> limit(frames.size()+1,1000000),time(frames.size()+1);
        limit[0]=0;
        for (unsigned pass=0;pass<=frames.size();++pass) {
            bool change=false;
            for (auto e:edges) if (limit[e.a]>limit[e.b]-e.lag) {
                limit[e.a]=limit[e.b]-e.lag;
                change=true;
                if (!e.a || pass==frames.size()) throw std::invalid_argument("NVX3 no MEM slack at "+
                    std::to_string(e.a)+" -> "+std::to_string(e.b)+" lag "+std::to_string(e.lag));
            }
            if (!change) break;
        }
        for (unsigned j=1;j<time.size();++j) time[j]=std::min(limit[j],frames[j-1].delta);
        for (unsigned pass=0;pass<=frames.size();++pass) {
            bool change=false;
            for (auto e:edges) if (time[e.b]<time[e.a]+e.lag) {
                time[e.b]=time[e.a]+e.lag;
                change=true;
                if (time[e.b]>limit[e.b] || pass==frames.size())
                    throw std::invalid_argument("NVX3 MEM constraint cycle");
            }
            if (!change) break;
        }
        for (unsigned j=1;j<time.size();++j) {
            frames[j-1].delta=time[j];
            frames[j-1].start+=time[j];
            if (frames[j-1].start<0) throw std::invalid_argument("NVX3 premature launch");
        }
        for (auto &m:mem) if (m.owner) {
            m.at+=time[m.owner]+m.offset;
            if (m.at<0) throw std::invalid_argument("NVX3 premature MEM transfer");
        }
        combine();
    }
};
} // namespace ftlpu::compiler::schedule::groups
