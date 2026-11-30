#pragma once
#include "ftlpu/compiler/Target/packed_fp4_page.hpp"
#include "ftlpu/software/runtime/binary.hpp"
#include "ftlpu/software/runtime/macro_bitstream.hpp"
#include <set>

namespace ftlpu::compiler::target {
namespace er = software::runtime;

struct PackedExpertPlan {
    std::size_t hidden, intermediate;
    er::BinaryBinding gate, up, weighted, result;

    enum class Source { Activation, Gate, Up, Down };
    struct Ingress {
        Source source;
        bool scale;
        std::size_t offset, tensorBytes;
        er::BinaryBinding binding;
    };
    struct Epoch {
        std::string name;
        std::size_t page;
        std::vector<Ingress> inputs;
    };
    static er::BinaryBinding operand(er::BindingLayout layout,std::size_t k,Hemisphere side) {
        er::BinaryBinding binding;
        const bool weight=layout==er::BindingLayout::PackedE2m1SxmColumns;
        const bool activation=layout==er::BindingLayout::Fp16PairPlanar;
        binding.layout=layout;
        binding.address_stride=1;
        binding.hemisphere_mask=1u<<static_cast<unsigned>(side);
        if(activation) {
            binding.slices={2,3};
            binding.shape={1,k};
            binding.element_type=er::BindingElementType::BF16;
            binding.byte_size=k*2;
        } else {
            binding.slices=weight?std::vector<std::uint16_t>{4,5,6,7}:std::vector<std::uint16_t>{8};
            binding.shape={32,weight?k/2:k/32};
            binding.element_type=er::BindingElementType::I8;
            binding.byte_size=binding.shape[0]*binding.shape[1];
        }
        binding.instruction_count=weight?k/8:k/32;
        return binding;
    }
    std::vector<Epoch> epochs(bool down) const {
        const auto k=down?intermediate:hidden;
        const auto outputs=down?hidden:intermediate;
        const auto count=outputs/(down?64:32);
        std::vector<Epoch> result;
        for(std::size_t page=0;page<count;++page) {
            Epoch epoch{std::string(down?"down_":"gate_up_")+std::to_string(page),page,{}};
            for(auto side:{Hemisphere::East,Hemisphere::West}) {
                const bool west=side==Hemisphere::West;
                const auto source=down?Source::Down:(west?Source::Up:Source::Gate);
                const auto tile=down?2*page+west:page;
                for(bool scale:{false,true}) {
                    auto binding=operand(scale?er::BindingLayout::Ue8m0SxmColumns:er::BindingLayout::PackedE2m1SxmColumns,k,side);
                    epoch.inputs.push_back({source,scale,tile*binding.byte_size,(outputs/32)*binding.byte_size,std::move(binding)});
                }
                if(!down && !page)
                    epoch.inputs.push_back({Source::Activation,false,0,2*k,operand(er::BindingLayout::Fp16PairPlanar,k,side)});
            }
            result.push_back(std::move(epoch));
        }
        return result;
    }
    static PackedExpertPlan create(const er::BinaryProgram& vector, std::size_t hidden,
            std::size_t intermediate, unsigned gateIndex, unsigned upIndex) {
        if (!hidden || hidden%64 || !intermediate || intermediate%32)
            throw std::invalid_argument("expected H aligned to 64 and intermediate aligned to 32");
        if(gateIndex==upIndex)throw std::invalid_argument("Gate and Up need distinct inputs");
        auto find=[&](er::BindingAccess access, unsigned index) {
            for(const auto& binding:vector.bindings)
                if(binding.access==access && binding.index==index) return binding;
            throw std::invalid_argument("missing SwiGLU binding");
        };
        PackedExpertPlan p{hidden,intermediate,find(er::BindingAccess::Input,gateIndex),
            find(er::BindingAccess::Input,upIndex),find(er::BindingAccess::Output,0),{}};
        for(const auto* b:{&p.gate,&p.up,&p.weighted}) {
            if(b->layout!=er::BindingLayout::Fp16PairPlanar || b->hemisphere_mask!=3 ||
               b->element_type!=er::BindingElementType::BF16 ||
               b->shape!=std::vector<std::uint64_t>{1,intermediate} ||
               b->slices.size()!=2 || b->slices[1]!=b->slices[0]+1 || b->address_stride!=1 ||
               b->byte_size!=2*intermediate || b->base_row<0 ||
               std::size_t(b->base_row)+intermediate/32>hw::kSramDepthRows)
                throw std::invalid_argument("SwiGLU binding needs resident mirrored contiguous BF16 planes: "+b->name);
            if(b->bank==0 && b->slices.front()<=8)
                throw std::invalid_argument("SwiGLU binding aliases the packed projection staging slice: "+b->name);
        }
        for(auto plane:p.gate.slices)
            if(p.gate.bank==p.up.bank && std::ranges::find(p.up.slices,plane)!=p.up.slices.end() &&
               p.gate.base_row<p.up.base_row+p.up.instruction_count &&
               p.up.base_row<p.gate.base_row+p.gate.instruction_count)
                throw std::invalid_argument("Gate/Up have overlapping live input rows");
        p.result=p.weighted;
        p.result.layout=er::BindingLayout::Fp16HemispherePairPlanar;
        p.result.slices={10,11}; p.result.bank=1; p.result.base_row=0;
        // Result MEM instructions are relocated per output tile. Keep their
        // queues separate from Down's invariant activation reads.
        if(p.weighted.bank==p.result.bank && (p.weighted.slices.front()<=11 && p.weighted.slices.back()>=10))
            p.result.slices={14,15};
        p.result.byte_size=hidden*2; p.result.instruction_count=hidden/64; p.result.shape={1,hidden};
        if(hidden/64>hw::kSramDepthRows) throw std::invalid_argument("expert output exceeds SRAM");
        return p;
    }
    static PackedFp4Port port(const er::BinaryBinding& b) {
        return {b.slices.front(),b.bank,std::size_t(b.base_row)};
    }
    void emit(std::ostream& ir,bool down) const {
        ir<<"module {\n  func.func @main() {\n";
        std::size_t drain=0;
        for(const auto side:{Hemisphere::East,Hemisphere::West}) {
            PackedFp4Placement loc;
            loc.side=side;
            if(down)loc.input=port(weighted);
            loc.output=port(down?result:(side==Hemisphere::East?gate:up));
            drain=std::max(drain,emitPackedFp4Page(ir,(down?intermediate:hidden)/32,true,false,true,&loc));
        }
        // The public VXM graph consumes a mirrored pair. Transfer the two
        // missing replicas directly over passive SR after accumulator drain.
        if(!down) for(auto side:{Hemisphere::East,Hemisphere::West}) {
            const auto& b=side==Hemisphere::East?gate:up;
            const auto dest=side==Hemisphere::East?Hemisphere::West:Hemisphere::East;
            const auto start=drain+hw::kTileRows;
            for(std::size_t byte=0;byte<2;++byte) {
                const auto slice=b.slices[byte];
                const auto end=start+2*(slice/hw::kMemSlicesPerGroup)+2;
                for(bool write:{false,true})
                    ir<<"    ftlpu.command.mem {opcode=\""<<(write?"write":"read")<<"\", cycle="<<(write?end:start)
                      <<":i64, queue="<<InstructionControlUnit::mem_queue(write?dest:side,slice,b.bank)
                      <<":i64, address="<<b.base_row<<":i64, packed_stream="<<(write?0:hw::kEastStreams)+20+byte
                      <<":i64, repeat_count=1:i64, repeat_interval=1:i64, address_stride=0:i64}\n";
                drain=std::max(drain,end+hw::kTileRows);
            }
        }
        ir<<"    return\n  }\n}\n";
    }
    // Only these MEM queues address the output pages. SXM, MXM and all
    // input queues keep the exact raw image emitted by the command compiler.
    er::BinaryProgram place(const er::BinaryProgram& base,bool down,std::size_t page) const {
        auto program=base;
        if(page>=(down?hidden/64:intermediate/32))throw std::out_of_range("expert page");
        std::set<std::size_t> outputs;
        for(auto side:{Hemisphere::East,Hemisphere::West})
            for(const auto* b:down?std::vector{&result}:std::vector{&gate,&up})
                for(auto slice:b->slices)outputs.insert(InstructionControlUnit::mem_queue(side,slice,b->bank));
        for(auto& q:program.queues) {
            if(q.kind!=er::QueueKind::Mem || !outputs.erase(q.index))continue;
            if(!q.packed_macro_imem)throw std::logic_error("expert MEM region requires raw-macro");
            auto relocated=er::decode_mem_macro_imem(*q.packed_macro_imem,q.index);
            for(auto& c:relocated.commands) {
                const auto word=std::uint64_t(c.words[0])|(std::uint64_t(c.words[1])<<32);
                auto mem=isa::decode_mem_instruction(word);
                mem.address+=page;
                if(mem.address>=hw::kSramDepthRows)throw std::out_of_range("expert result SRAM");
                const auto encoded=isa::encode_mem_instruction(mem);
                c.words[0]=std::uint32_t(encoded); c.words[1]=std::uint32_t(encoded>>32);
            }
            relocated.packed_macro_imem=er::pack_mem_macro_imem(er::encode_mem_macro_bitstream(relocated));
            relocated.requires_raw_macro=true;
            q=std::move(relocated);
        }
        if(!outputs.empty() || program.queue_link_source.required)throw std::logic_error("incomplete expert relocation");
        return program;
    }
};
} // namespace ftlpu::compiler::target
