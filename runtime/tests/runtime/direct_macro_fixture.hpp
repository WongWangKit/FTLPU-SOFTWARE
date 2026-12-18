#pragma once
#include "ftlpu/software/runtime/binary.hpp"
#include "ftlpu/compiler/Target/vector32_triangular_schedule.hpp"
#include "ftlpu/compiler/Native/resident_vector_timing.hpp"
#include "ftlpu/compiler/Dialect/Schedule/Analysis/affine_domains.hpp"
#include <map>
namespace ftlpu::test {
class DirectMacroFixture {
    using QueueKey=std::pair<software::runtime::QueueKind,std::size_t>;
    std::map<QueueKey,software::runtime::QueueProgram> queues;
    void add(QueueKey key,software::runtime::QueueCommand command){
        auto& q=queues[key];q.kind=key.first;q.index=key.second;q.commands.push_back(std::move(command));
    }
public:
    void mem(std::size_t queue,std::size_t cycle,const compiler::MemAddressDomain& domain){
        // These standalone kernel fixtures use affine rectangles. The production
        // compiler handles blocked and higher-rank domains in its materializer.
        if(domain.loop.counts[2]!=1)throw std::invalid_argument("fixture expects a rectangle");
        const auto instruction=compiler::detail::mem_domain_instruction(domain,{});
        const auto raw=isa::encode_mem_instruction(instruction);
        software::runtime::QueueCommand native{0,software::runtime::InstructionKind::Mem,2,
            {std::uint32_t(raw),std::uint32_t(raw>>32),0,0}};
        add({software::runtime::QueueKind::Mem,queue},software::runtime::encode_macro_schedule_command(native,
            {cycle,domain.loop.counts[0],domain.loop.cycle_strides[0],domain.address.inner_stride,
             domain.loop.counts[1],domain.loop.cycle_strides[1],domain.address.middle_stride,IcuInductionTarget::MemAddress}));
    }
    void sxm(std::size_t side,std::size_t cycle,std::size_t count,std::size_t interval,const SxmInstruction& instruction){
        const auto kind=instruction.opcode==SxmOpcode::VectorRotate?software::runtime::QueueKind::SxmPermute:software::runtime::QueueKind::SxmTranspose;
        add({kind,side},software::runtime::encode_macro_schedule_command(software::runtime::encode_sxm_command(instruction),
            {cycle,count,interval,0,1,1,0,IcuInductionTarget::None}));
    }
    VxmProgram vector;
    void vxm(const std::vector<compiler::Vector32SolveVxmIssue>& stages) {
        using compiler::SolveSource;
        for (std::size_t i=0; i<stages.size();) {
            const auto& launch = stages[i++];
            const auto& head = launch.instruction;
            if (launch.queue != 0 || i == stages.size() || stages[i].queue != 1 ||
                    stages[i].cycle != launch.cycle)
                throw std::invalid_argument("unpaired vector solve head");
            VxmCommand command;
            auto& config = command.resident.config;
            config.active[0] = config.active[1] = true;
            config.global.lhs = config.global.rhs = rtl::Format::Bf16;
            config.global.compute = rtl::Format::Fp32;
            config.words[0] = unsigned(head.operation);
            if (head.rhs.kind == SolveSource::Immediate) {
                config.words[0] |= 1u << 5;
                command.immediate[0] = std::bit_cast<std::uint32_t>(head.rhs.immediate);
            } else if (head.rhs.kind != SolveSource::StreamBFloat16)
                throw std::invalid_argument("unsupported solve operand");
            const auto& tail = stages[i].instruction;
            bool accumulate = tail.accumulator_write;
            config.words[1] = unsigned(tail.operation) | (accumulate ? (3u << 3) : 0);
            std::size_t count = 0;
            do {
                const auto& part = stages[i++].instruction;
                if (part.accumulator_write != accumulate || part.operation != tail.operation ||
                    (accumulate && (part.accumulator_reset != (count==0) ||
                    part.accumulator_emit != (count+part.repeat_count == head.repeat_count))))
                    throw std::invalid_argument("inconsistent accumulator phase");
                count += part.repeat_count;
            } while (i < stages.size() && stages[i].queue == 1);
            if (count != head.repeat_count || count > 1023 || launch.cycle < 3)
                throw std::invalid_argument("invalid resident solve launch");
            command.resident.accumulate = accumulate;
            command.resident.output_each = !accumulate;
            command.resident.count = count;
            command.resident.interval = compiler::native::resident_vector_timing(
                0, hw::kTileRows, count, 2, false, head.operation == rtl::VxmOperation::Multiply,
                0, false).ii;
            vector.runs.push_back({std::uint32_t(launch.cycle-3),command,false});
        }
    }
    void load(InstructionControlUnit& icu){
        std::vector<software::runtime::QueueProgram> program;
        for(auto& [key,queue]:queues)program.push_back(std::move(queue));
        software::runtime::load_queue_programs_into_icu(program,icu);
        if (vector.runs.empty()) return;
        software::runtime::BinaryProgram binary;
        binary.native_compute_images.push_back({
            software::runtime::NativeComputeImage::Kind::Vxm, 0, encode_vxm_program_image(vector)});
        for (const auto& image : software::runtime::prepare_program_images(binary, 0)) {
            const auto& desc = image.descriptor;
            icu.validate_program_image(desc);
            for (std::size_t w = 0; w < desc.word_count(); ++w)
                icu.write_program_word(desc, w, image.bytes.data() + w * desc.word_bytes());
            icu.seal_program_image(desc);
        }
    }
};
}
