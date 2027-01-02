#pragma once

#include "ftlpu/software/runtime/macro_bitstream.hpp"
#include "ftlpu/software/runtime/session_memory_planner.hpp"
#include "ftlpu/software/runtime/planar_input_footprint.hpp"
#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace ftlpu::compiler::target::row_residency {
namespace rt = ftlpu::software::runtime;

// An admission test at the package boundary. Inputs must already have a
// complete immutable layout in the emitted program. This pass never changes
// a queue, a time, a MEM address or a computation. Unknown writes close
// the entire proof. The public executable's physical bank is part of a port.
class Footprint {
    using I = std::int64_t;
    using ICU = InstructionControlUnit;
    using Binding = rt::BinaryBinding;
    using Interval=rt::planar_ingress::Span;
    std::map<std::size_t,std::vector<Interval>> writes;
    I depth=0;
    std::string problem;

    bool scan(const rt::QueueProgram& q) {
        if (q.index >= ICU::kMemQueues) return false;
        for (const auto& entry : q.commands) {
            if (!rt::is_macro_schedule_command(entry) ||
                entry.instruction_kind != rt::InstructionKind::Mem ||
                entry.word_count < 1 || entry.word_count > 2) return false;
            const auto word=entry.words[0] | (std::uint64_t(entry.words[1])<<32);
            const auto op=isa::decode_mem_instruction(word);
            if (op.opcode == MemOpcode::Read) continue;
            if (op.opcode != MemOpcode::Write || op.address >= std::size_t(depth)) return false;
            const auto macro=rt::decode_macro_schedule_command(entry);
            if (macro.induction_target != IcuInductionTarget::MemAddress &&
                macro.induction_target != IcuInductionTarget::None) return false;
            I lo=op.address,hi=lo;
            // Reject an out-of-bank corner before forming an affine product.
            // Holes are charged as writes. This includes passive tap writes.
            auto extend=[&](std::size_t count,I stride) {
                if (count==0 || stride < -depth || stride > depth) return false;
                if (!stride) return true;
                if (macro.induction_target != IcuInductionTarget::MemAddress ||
                    count>std::size_t(depth)) return false;
                const I delta=I(count-1)*stride;
                lo+=std::min<I>(delta,0);
                hi+=std::max<I>(delta,0);
                return lo>=0 && hi<depth;
            };
            if (!extend(macro.inner_count,macro.inner_stride) ||
                !extend(macro.outer_count,macro.outer_stride)) return false;
            writes[q.index].push_back({lo,hi+1});
        }
        return true;
    }

public:
    explicit Footprint(const rt::BinaryProgram& image) {
        const auto& h=image.hardware;
        depth=std::min(h.sram_depth_rows,h.words_per_bank);
        if(!rt::planar_ingress::static_image(image)) {problem="dynamic image or target"; return;}
        bool any=false;
        for(const auto& q:image.queues) {
            if (q.kind!=rt::QueueKind::Mem) continue;
            // Inspect the bytes the runner loads, including packed Macro.
            if (q.packed_macro_imem) {
                const auto actual=rt::decode_mem_macro_imem(*q.packed_macro_imem,q.index);
                if (!scan(actual)) {problem="packed MEM queue"; return;}
                any|=!actual.commands.empty();
            } else {
                if (!scan(q)) {problem="non-affine MEM queue"; return;}
                any|=!q.commands.empty();
            }
        }
        if (!any) problem="missing MEM image";
    }
    const std::string& rejection() const {return problem;}
    bool disjointIngress(const rt::BinaryProgram& image,const Binding& candidate) const {
        return problem.empty() && rt::planar_ingress::independent(image,candidate);
    }
    bool survives(const rt::BinaryProgram& image,const Binding& candidate) const {
        if (!disjointIngress(image,candidate)) return false;
        bool safe=true;
        return rt::planar_ingress::visit(candidate,depth,[&](auto port,Interval rows) {
            auto it=writes.find(port);
            if (it!=writes.end()) for (auto w : it->second)
                if (rows.overlaps(w)) {safe=false; break;}
        }) && safe;
    }
};

// Each batch member owns a fully lowered image. Logical slices come from the
// typed producer links; bytes are checked again at the actual binding. Equal
// values from unrelated inputs never create a dependency.
struct Input {
    std::string view; // Empty for changing, private, or unproven inputs.
    std::string digest;
};
struct BoundImage {
    rt::BinaryProgram program;
    std::map<std::uint32_t,Input> inputs;
};
struct Operand {
    std::size_t image;
    std::uint32_t binding;
};
struct Handoff {
    std::size_t to;
    std::uint32_t fromBinding,toBinding;
    std::uint64_t bytes;
};
struct Series {
    rt::ModelPackage package;
    std::vector<Operand> uploads;
    std::vector<Handoff> reuses;
};

inline Series join(std::vector<BoundImage> images) {
    if (images.size()<2 || images.size()>64) throw std::invalid_argument("expected 2..64 row images");
    struct Previous {
        std::uint32_t index;
        Input source;
        std::size_t slot;
    };
    Series plan;
    auto& package=plan.package;
    package.model_name="row_session";
    package.architecture="native_icu";
    std::map<std::string,Previous> previous;
    for (std::size_t i=0;i<images.size();++i) {
        auto& x=images[i];
        const auto& p=x.program;
        if (i && package.executables.back().program.target_abi!=p.target_abi)
            throw std::invalid_argument("mixed row session targets");
        Footprint fp(p);
        if (!fp.rejection().empty()) throw std::invalid_argument("not a static row image: "+fp.rejection());
        const auto tag=std::to_string(i);
        rt::ModelInvocation launch;
        launch.executable_index=std::uint32_t(i);
        launch.name="task"+tag;
        std::map<std::string,Previous> next;
        std::set<std::uint32_t> slots;
        std::uint32_t outputIndex=0;
        for (std::size_t j=0;j<p.bindings.size();++j) {
            const auto& b=p.bindings[j];
            if (b.initializer!=rt::BindingInitializer::None || b.paged_weight || b.role=="prefetch.input")
                throw std::invalid_argument("implicit row initialization or transfer");
            if (b.access==rt::BindingAccess::Internal) continue;
            if (b.access==rt::BindingAccess::Output) {
                auto value="output"+tag;
                launch.outputs.push_back({b.index,value});
                package.values.push_back({value,b.element_type,b.shape,false,true});
                continue;
            }
            if (b.access!=rt::BindingAccess::Input || !slots.insert(b.index).second)
                throw std::invalid_argument("invalid row input index");
            const auto& input=x.inputs.at(b.index);
            bool held=false;
            if (!input.view.empty()) {
                if (b.layout!=rt::BindingLayout::Fp16PairPlanar ||
                    b.element_type!=rt::BindingElementType::BF16 || !b.byte_size ||
                    input.digest.size()!=64)
                    throw std::invalid_argument("invalid row view");
                auto prev=previous.find(input.view);
                if (prev!=previous.end()) {
                    const auto& origin=prev->second;
                    if (origin.source.digest!=input.digest)
                        throw std::invalid_argument("same immutable view changed contents");
                    auto& earlier=package.executables.back().program;
                    const auto& a=earlier.bindings.at(origin.slot);
                    // This call can overwrite the value after its last read,
                    // but its upload phase must leave the whole entry intact.
                    if (rt::bindings_physically_alias(a,b) && fp.disjointIngress(p,b)) {
                        auto edge=a;
                        auto id="keep"+std::to_string(i-1)+"."+std::to_string(a.index);
                        if (!outputIndex) {
                            for (const auto& e:earlier.bindings) {
                                if (e.index==UINT32_MAX) throw std::invalid_argument("no row binding indices");
                                outputIndex=std::max(outputIndex,e.index+1);
                            }
                        }
                        if (outputIndex==UINT32_MAX) throw std::invalid_argument("too many row bindings");
                        edge.index=outputIndex++;
                        edge.name=id;
                        edge.role="activation";
                        edge.access=rt::BindingAccess::Output;
                        edge.ready_cycle=earlier.max_cycle;
                        package.values.push_back({id,b.element_type,b.shape,false,false});
                        package.invocations.back().outputs.push_back({edge.index,id});
                        launch.inputs.push_back({b.index,id});
                        plan.reuses.push_back({i,origin.index,b.index,b.byte_size});
                        earlier.bindings.push_back(std::move(edge));
                        held=true;
                    }
                }
                if (fp.survives(p,b) && !next.emplace(input.view,Previous{b.index,input,j}).second)
                    throw std::invalid_argument("row source repeated within an image");
            }
            if (!held) {
                auto value="input"+std::to_string(plan.uploads.size());
                plan.uploads.push_back({i,b.index});
                launch.inputs.push_back({b.index,value});
                package.values.push_back({value,b.element_type,b.shape,true,false});
            }
        }
        if (launch.outputs.size()!=1 || slots.empty() || x.inputs.size()!=slots.size())
            throw std::invalid_argument("not a single-output row call");
        previous=std::move(next);
        package.invocations.push_back(std::move(launch));
        package.executables.push_back({"program"+tag,std::move(x.program)});
    }
    // Confirm the actual session planner sees no device copy or relocation.
    auto memory=rt::SessionMemoryPlanner::plan(package);
    std::size_t aliases=0,loads=0;
    for (const auto& task:memory.invocations)
        for (const auto& port:task.inputs) {
            if (port.transfer==rt::SessionTransferKind::DeviceAlias) ++aliases;
            else if (port.transfer==rt::SessionTransferKind::HostUpload) ++loads;
            else throw std::invalid_argument("unexpected row session transfer");
        }
    if (aliases!=plan.reuses.size() || loads!=plan.uploads.size())
        throw std::logic_error("inconsistent row session proof");
    return plan;
}
} // namespace ftlpu::compiler::target::row_residency
