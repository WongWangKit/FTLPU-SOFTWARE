#include "ftlpu/software/runtime/physical_mem_image.hpp"
#include "ftlpu/software/runtime/macro_bitstream.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <tuple>

namespace ftlpu::software::runtime {
namespace {

constexpr unsigned kCompactStartDeltaBits = 22;
constexpr unsigned kCompactAddressDeltaBits = 14;
constexpr unsigned kMemAddressBits = static_cast<unsigned>(
    std::bit_width(hw::kSramDepthRows - 1));

class BitWriter {
  public:
    void bit(bool value)
    {
        if ((bits_ & 7u) == 0)
            bytes_.push_back(0);
        if (value)
            bytes_.back() |= static_cast<std::uint8_t>(1u << (bits_ & 7u));
        ++bits_;
    }

    void bits(std::uint64_t value, unsigned width)
    {
        for (unsigned i = 0; i < width; ++i)
            bit(((value >> i) & 1u) != 0);
    }

    std::vector<std::uint8_t> take() { return std::move(bytes_); }
    std::uint64_t size() const { return bits_; }

  private:
    std::vector<std::uint8_t> bytes_;
    std::uint64_t bits_{0};
};

class BitReader {
  public:
    BitReader(const std::vector<std::uint8_t>& bytes, std::uint64_t bits)
        : bytes_(bytes), bits_(bits)
    {
        if (bits > static_cast<std::uint64_t>(bytes.size()) * 8)
            throw std::invalid_argument(
                "MEM Macro bit count exceeds byte payload");
    }

    bool bit()
    {
        require(1);
        const bool result =
            ((bytes_[position_ / 8] >> (position_ & 7u)) & 1u) != 0;
        ++position_;
        return result;
    }

    std::uint64_t bits(unsigned width)
    {
        if (width > 64)
            throw std::invalid_argument("bit field is wider than 64 bits");
        require(width);
        std::uint64_t result = 0;
        for (unsigned i = 0; i < width; ++i)
            if (bit())
                result |= std::uint64_t{1} << i;
        return result;
    }

    std::uint64_t remaining() const { return bits_ - position_; }

  private:
    void require(std::uint64_t count) const
    {
        if (count > bits_ - position_)
            throw std::runtime_error("truncated MEM Macro bitstream");
    }

    const std::vector<std::uint8_t>& bytes_;
    std::uint64_t bits_{0};
    std::uint64_t position_{0};
};

std::uint64_t unsigned_limit(unsigned width)
{
    return width == 64 ? std::numeric_limits<std::uint64_t>::max()
                       : ((std::uint64_t{1} << width) - 1);
}

bool fits_unsigned(std::uint64_t value, unsigned width)
{
    return value <= unsigned_limit(width);
}

bool fits_signed(std::int64_t value, unsigned width)
{
    const auto limit = std::int64_t{1} << (width - 1);
    return value >= -limit && value < limit;
}

void write_signed(BitWriter& writer, std::int64_t value, unsigned width)
{
    if (!fits_signed(value, width))
        throw std::invalid_argument("signed MEM Macro field does not fit");
    writer.bits(static_cast<std::uint64_t>(value) & unsigned_limit(width),
                width);
}

std::int64_t read_signed(BitReader& reader, unsigned width)
{
    const auto raw = reader.bits(width);
    const auto sign = std::uint64_t{1} << (width - 1);
    if ((raw & sign) == 0)
        return static_cast<std::int64_t>(raw);
    return static_cast<std::int64_t>(raw | ~unsigned_limit(width));
}

std::uint64_t instruction_word(const QueueCommand& command)
{
    return command.words[0] |
           (static_cast<std::uint64_t>(command.words[1]) << 32);
}

struct MacroRecord {
    MemInstruction instruction{};
    IcuMacroSchedule schedule{};
};

MacroRecord decode_record(const QueueCommand& command)
{
    if (!is_macro_schedule_command(command) ||
        command.instruction_kind != InstructionKind::Mem ||
        command.word_count == 0 || command.word_count > 2)
        throw std::invalid_argument(
            "MEM Macro bitstream requires all-Macro MEM commands");
    return {isa::decode_mem_instruction(instruction_word(command)),
            decode_macro_schedule_command(command)};
}

enum class Shape : std::uint8_t {
    Single = 0,
    Inner1D = 1,
    Outer1D = 2,
    Full2D = 3
};

Shape shape_of(const IcuMacroSchedule& schedule)
{
    if (schedule.inner_count == 1 && schedule.outer_count == 1)
        return Shape::Single;
    if (schedule.outer_count == 1)
        return Shape::Inner1D;
    if (schedule.inner_count == 1)
        return Shape::Outer1D;
    return Shape::Full2D;
}

bool same_template(const MacroRecord& a, const MacroRecord& b)
{
    const auto shape = shape_of(a.schedule);
    if (shape != shape_of(b.schedule) ||
        a.instruction.opcode != b.instruction.opcode ||
        a.instruction.stream != b.instruction.stream ||
        a.instruction.map_stream != b.instruction.map_stream ||
        a.instruction.preserve_stream != b.instruction.preserve_stream ||
        a.instruction.delay3 != b.instruction.delay3 ||
        a.schedule.induction_target != b.schedule.induction_target)
        return false;
    if ((shape == Shape::Inner1D || shape == Shape::Full2D) &&
        (a.schedule.inner_count != b.schedule.inner_count ||
         a.schedule.inner_interval != b.schedule.inner_interval ||
         a.schedule.inner_stride != b.schedule.inner_stride))
        return false;
    return (shape != Shape::Outer1D && shape != Shape::Full2D) ||
           (a.schedule.outer_count == b.schedule.outer_count &&
            a.schedule.outer_interval == b.schedule.outer_interval &&
            a.schedule.outer_stride == b.schedule.outer_stride);
}

bool compact_schedule(const IcuMacroSchedule& schedule)
{
    const auto shape = shape_of(schedule);
    if ((shape == Shape::Inner1D || shape == Shape::Full2D) &&
        (!fits_unsigned(schedule.inner_count - 1, 11) ||
         !fits_unsigned(schedule.inner_interval - 1, 8) ||
         !fits_signed(schedule.inner_stride, 10)))
        return false;
    if (shape == Shape::Outer1D || shape == Shape::Full2D) {
        const auto innerSpan =
            (schedule.inner_count - 1) * schedule.inner_interval;
        if (schedule.outer_interval <= innerSpan)
            return false;
        const auto residualMinusOne = schedule.outer_interval - innerSpan - 1;
        if (!fits_unsigned(schedule.outer_count - 1, 9) ||
            !fits_unsigned(residualMinusOne, 15) ||
            !fits_signed(schedule.outer_stride, 12))
            return false;
    }
    return true;
}

bool compact_template(const MacroRecord& record)
{
    const auto& instruction = record.instruction;
    const auto& schedule = record.schedule;
    if ((instruction.opcode != MemOpcode::Read &&
         instruction.opcode != MemOpcode::Write &&
         !is_diagonal_mem_access(instruction.opcode)) ||
        instruction.stream > 63 || instruction.map_stream != 0 ||
        schedule.induction_target != IcuInductionTarget::MemAddress)
        return false;
    return compact_schedule(schedule);
}

void write_template(BitWriter& writer, const MacroRecord& record,
                    MemMacroBitstreamStats& stats)
{
    if (!compact_template(record)) {
        writer.bit(true);
        const auto instruction =
            isa::encode_mem_instruction(record.instruction);
        writer.bits(instruction, 32);
        writer.bits(record.schedule.inner_count, 32);
        writer.bits(record.schedule.inner_interval, 32);
        writer.bits(static_cast<std::uint32_t>(record.schedule.inner_stride),
                    32);
        writer.bits(record.schedule.outer_count, 32);
        writer.bits(record.schedule.outer_interval, 32);
        writer.bits(static_cast<std::uint32_t>(record.schedule.outer_stride),
                    32);
        writer.bits(static_cast<std::uint8_t>(record.schedule.induction_target),
                    2);
        ++stats.extended_template_runs;
        return;
    }

    const auto shape = shape_of(record.schedule);
    const bool diagonal = is_diagonal_mem_access(record.instruction.opcode);
    const bool special = diagonal || record.instruction.delay3;
    writer.bit(special);
    if (special) writer.bits(isa::kMemCompactEscape, 3);
    writer.bits(static_cast<std::uint8_t>(shape), 2);
    writer.bit(record.instruction.opcode == MemOpcode::Write ||
               record.instruction.opcode == MemOpcode::DiagonalWrite);
    if (special) writer.bit(diagonal);
    writer.bits(record.instruction.stream, 6);
    if (special) writer.bit(record.instruction.delay3);
    writer.bit(record.instruction.preserve_stream);
    if (shape == Shape::Inner1D || shape == Shape::Full2D) {
        writer.bits(record.schedule.inner_count - 1, 11);
        writer.bits(record.schedule.inner_interval - 1, 8);
        write_signed(writer, record.schedule.inner_stride, 10);
    }
    if (shape == Shape::Outer1D || shape == Shape::Full2D) {
        const auto innerSpan =
            (record.schedule.inner_count - 1) * record.schedule.inner_interval;
        writer.bits(record.schedule.outer_count - 1, 9);
        writer.bits(record.schedule.outer_interval - innerSpan - 1, 15);
        write_signed(writer, record.schedule.outer_stride, 12);
    }
    ++stats.compact_template_runs;
}

MacroRecord read_template(BitReader& reader)
{
    MacroRecord result;
    const bool escape = reader.bit();
    const auto op = escape ? reader.bits(3) : 0;
    if (escape && op != isa::kMemCompactEscape) {
        result.instruction = isa::decode_mem_instruction(op | (reader.bits(29) << 3));
        result.schedule.inner_count = reader.bits(32);
        result.schedule.inner_interval = reader.bits(32);
        result.schedule.inner_stride =
            static_cast<std::int32_t>(reader.bits(32));
        result.schedule.outer_count = reader.bits(32);
        result.schedule.outer_interval = reader.bits(32);
        result.schedule.outer_stride =
            static_cast<std::int32_t>(reader.bits(32));
        result.schedule.induction_target =
            static_cast<IcuInductionTarget>(reader.bits(2));
        return result;
    }

    const auto shape = static_cast<Shape>(reader.bits(2));
    if (escape) {
        result.instruction = isa::decode_mem_compact_header(
            1u | (unsigned(op) << 1) | (unsigned(shape) << 4) | (unsigned(reader.bits(10)) << 6));
    } else {
        const bool write = reader.bit();
        const auto stream = static_cast<std::size_t>(reader.bits(6));
        const bool preserve = reader.bit();
        result.instruction = write
            ? (preserve ? MemInstruction::WriteTap(0, stream) : MemInstruction::Write(0, stream))
            : MemInstruction::Read(0, stream);
    }
    result.schedule =
        IcuMacroSchedule{0, 1, 1, 0, 1, 1, 0, IcuInductionTarget::MemAddress};
    if (shape == Shape::Inner1D || shape == Shape::Full2D) {
        result.schedule.inner_count = reader.bits(11) + 1;
        result.schedule.inner_interval = reader.bits(8) + 1;
        result.schedule.inner_stride = read_signed(reader, 10);
    }
    if (shape == Shape::Outer1D || shape == Shape::Full2D) {
        result.schedule.outer_count = reader.bits(9) + 1;
        const auto residual = reader.bits(15) + 1;
        result.schedule.outer_interval =
            residual +
            (result.schedule.inner_count - 1) * result.schedule.inner_interval;
        result.schedule.outer_stride = read_signed(reader, 12);
    }
    return result;
}

void write_prefix(BitWriter& writer, std::size_t index)
{
    static constexpr std::array<const char*, 7> codes{
        "0", "10", "1100", "1101", "11100", "11101", "11110"};
    for (const char* p = codes[index]; *p != '\0'; ++p)
        writer.bit(*p == '1');
}

std::size_t read_prefix(BitReader& reader)
{
    if (!reader.bit())
        return 0;
    if (!reader.bit())
        return 1;
    if (!reader.bit())
        return reader.bit() ? 3 : 2;
    if (!reader.bit())
        return reader.bit() ? 5 : 4;
    return reader.bit() ? 7 : 6; // 7 is the escape symbol.
}

bool compact_delta(const MemMacroDelta& delta)
{
    return fits_unsigned(delta.start_cycle, kCompactStartDeltaBits) &&
           fits_signed(delta.address, kCompactAddressDeltaBits);
}

void write_delta(BitWriter& writer, const MemMacroDelta& delta,
                 const MemMacroBitstream& image, MemMacroBitstreamStats& stats)
{
    for (std::size_t i = 0; i < image.delta_count; ++i) {
        if (image.deltas[i].start_cycle == delta.start_cycle &&
            image.deltas[i].address == delta.address) {
            write_prefix(writer, i);
            ++stats.dictionary_transitions;
            return;
        }
    }
    writer.bits(0x1f, 5); // 11111 escape
    ++stats.escaped_transitions;
    if (compact_delta(delta)) {
        writer.bit(false);
        writer.bits(delta.start_cycle, kCompactStartDeltaBits);
        write_signed(writer, delta.address, kCompactAddressDeltaBits);
    } else {
        writer.bit(true);
        writer.bits(delta.start_cycle, 32);
        writer.bits(static_cast<std::uint32_t>(delta.address), 32);
        ++stats.wide_escaped_transitions;
    }
}

MemMacroDelta read_delta(BitReader& reader, const MemMacroBitstream& image)
{
    const auto symbol = read_prefix(reader);
    if (symbol < image.delta_count)
        return image.deltas[symbol];
    if (symbol != 7)
        throw std::runtime_error(
            "MEM Macro delta code references a missing dictionary entry");
    if (!reader.bit())
        return {static_cast<std::uint32_t>(reader.bits(kCompactStartDeltaBits)),
                static_cast<std::int32_t>(
                    read_signed(reader, kCompactAddressDeltaBits))};
    return {static_cast<std::uint32_t>(reader.bits(32)),
            static_cast<std::int32_t>(reader.bits(32))};
}

QueueCommand make_command(const MacroRecord& record)
{
    auto instruction = record.instruction;
    const auto encoded = isa::encode_mem_instruction(instruction);
    QueueCommand command{
        static_cast<isa::EncodedIcuCommand>(isa::IcuCommandOpcode::Instruction),
        InstructionKind::Mem,
        static_cast<std::uint16_t>((encoded >> 32) == 0 ? 1 : 2),
        {static_cast<std::uint32_t>(encoded),
         static_cast<std::uint32_t>(encoded >> 32), 0, 0},
    };
    return encode_macro_schedule_command(std::move(command), record.schedule);
}

bool is_sxm_macro_kind(QueueKind kind)
{
    return kind == QueueKind::SxmTranspose || kind == QueueKind::SxmPermute;
}


bool compact_sxm_delta(const SxmMacroDelta& delta)
{
    return fits_unsigned(delta.start_cycle, kCompactStartDeltaBits) &&
           fits_signed(delta.operand, kCompactAddressDeltaBits);
}

void write_sxm_delta(BitWriter& writer, const SxmMacroDelta& delta,
                     const SxmMacroBitstream& image,
                     SxmMacroBitstreamStats& stats)
{
    for (std::size_t i = 0; i < image.delta_count; ++i) {
        if (image.deltas[i].start_cycle == delta.start_cycle &&
            image.deltas[i].operand == delta.operand) {
            write_prefix(writer, i);
            ++stats.dictionary_transitions;
            return;
        }
    }
    writer.bits(0x1f, 5);
    ++stats.escaped_transitions;
    if (compact_sxm_delta(delta)) {
        writer.bit(false);
        writer.bits(delta.start_cycle, kCompactStartDeltaBits);
        write_signed(writer, delta.operand, kCompactAddressDeltaBits);
    } else {
        writer.bit(true);
        writer.bits(delta.start_cycle, 32);
        writer.bits(static_cast<std::uint32_t>(delta.operand), 32);
        ++stats.wide_escaped_transitions;
    }
}

SxmMacroDelta read_sxm_delta(BitReader& reader, const SxmMacroBitstream& image)
{
    const auto symbol = read_prefix(reader);
    if (symbol < image.delta_count)
        return image.deltas[symbol];
    if (symbol != 7)
        throw std::runtime_error(
            "SXM Macro delta code references a missing dictionary entry");
    if (!reader.bit())
        return {static_cast<std::uint32_t>(reader.bits(kCompactStartDeltaBits)),
                static_cast<std::int32_t>(
                    read_signed(reader, kCompactAddressDeltaBits))};
    return {static_cast<std::uint32_t>(reader.bits(32)),
            static_cast<std::int32_t>(reader.bits(32))};
}


SxmMacroBitstream encode_sxm_macro_bitstream_impl(const QueueProgram& queue)
{
    SxmMacroBitstream image;
    image.kind=queue.kind;
    image.command_count=static_cast<std::uint32_t>(queue.commands.size());
    image.stats.command_count=image.command_count;
    if (queue.commands.empty()) return image;
    const bool transpose=queue.kind==QueueKind::SxmTranspose;
    std::vector<std::pair<SxmInstruction,IcuMacroSchedule>> records;
    std::map<std::uint32_t,std::size_t> frequencies;
    std::uint64_t previous=0, previousEnd=0;
    for (const auto& command:queue.commands) {
        auto schedule=decode_macro_schedule_command(command);
        auto instruction=decode_sxm_command(command);
        if (transpose == (instruction.opcode == SxmOpcode::VectorRotate))
            throw std::invalid_argument("SXM operand does not belong to this queue");
        if (schedule.induction_target != IcuInductionTarget::None || schedule.inner_stride || schedule.outer_stride)
            throw std::invalid_argument("SXM macro cannot induce operand addresses");
        (void)IcuActiveMacroContextCodec256<SxmInstruction>::pack_initial(schedule,instruction);
        if (!records.empty()) {
            if (schedule.start_cycle<=previousEnd) throw std::invalid_argument("SXM Macro executions overlap");
            ++frequencies[static_cast<std::uint32_t>(schedule.start_cycle-previous)];
        }
        previous=schedule.start_cycle;
        previousEnd=previous+(schedule.inner_count-1)*schedule.inner_interval+(schedule.outer_count-1)*schedule.outer_interval;
        records.emplace_back(std::move(instruction),schedule);
    }
    std::vector<std::pair<std::uint32_t,std::size_t>> common(frequencies.begin(),frequencies.end());
    std::stable_sort(common.begin(),common.end(),[](auto a,auto b){return a.second>b.second;});
    for (const auto& [delta,count]:common) {
        if (image.delta_count==image.deltas.size()) break;
        if (fits_unsigned(delta,kCompactStartDeltaBits)) image.deltas[image.delta_count++]={delta,0};
    }
    BitWriter writer;
    writer.bits(records.front().second.start_cycle,32);
    const auto same=[](const auto& a,const auto& b) {
        const auto& x=a.second; const auto& y=b.second;
        return encode_sxm_command(a.first).words==encode_sxm_command(b.first).words
            && encode_sxm_command(a.first).extension_words==encode_sxm_command(b.first).extension_words
            && x.inner_count==y.inner_count && x.inner_interval==y.inner_interval
            && x.outer_count==y.outer_count && x.outer_interval==y.outer_interval;
    };
    for (std::size_t i=0;i<records.size();) {
        std::size_t end=i+1;
        while(end<records.size() && end-i<65536 && same(records[i],records[end])) ++end;
        writer.bit(end-i>1); if(end-i>1) writer.bits(end-i-1,16);
        const auto& [instruction,schedule]=records[i];
        const bool compact = compact_schedule(schedule);
        writer.bit(!compact);
        const auto shape=shape_of(schedule);
        writer.bits(isa::encode_sxm_stream_operand(instruction), isa::kSxmStreamOperandBits);
        if (compact) {
            writer.bits(static_cast<unsigned>(shape),2);
            writer.bits(static_cast<unsigned>(IcuInductionTarget::None),2);
        }
        if(!compact) {
            writer.bits(schedule.inner_count,32);writer.bits(schedule.inner_interval,32);writer.bits(0,32);
            writer.bits(schedule.outer_count,32);writer.bits(schedule.outer_interval,32);writer.bits(0,32);writer.bits(0,2);
            ++image.stats.extended_template_runs;
        } else {
            if(shape==Shape::Inner1D || shape==Shape::Full2D) {
                writer.bits(schedule.inner_count-1,11);writer.bits(schedule.inner_interval-1,8);writer.bits(0,10);
            }
            if(shape==Shape::Outer1D || shape==Shape::Full2D) {
                writer.bits(schedule.outer_count-1,9);
                writer.bits(schedule.outer_interval-(schedule.inner_count-1)*schedule.inner_interval-1,15);writer.bits(0,12);
            }
            ++image.stats.compact_template_runs;
        }
        for(std::size_t j=i;j<end;++j) if(j) write_sxm_delta(writer,
            {static_cast<std::uint32_t>(records[j].second.start_cycle-records[j-1].second.start_cycle),0},image,image.stats);
        ++image.stats.run_count;i=end;
    }
    image.bit_count=writer.size();image.bytes=writer.take();image.stats.stream_bits=image.bit_count;
    image.stats.dictionary_bits=image.delta_count*36;
    return image;
}

QueueProgram decode_sxm_macro_bitstream_impl(const SxmMacroBitstream& image,std::size_t index)
{
    if(image.version!=1 || image.delta_count>image.deltas.size()) throw std::invalid_argument("invalid SXM Macro image");
    QueueProgram queue{image.kind,index,{}};
    if(!image.command_count) {
        if(image.bit_count || image.delta_count) throw std::invalid_argument("empty SXM Macro has payload");
        return queue;
    }
    BitReader reader(image.bytes,image.bit_count);
    std::uint64_t cycle=reader.bits(32);
    const bool transpose=image.kind==QueueKind::SxmTranspose;
    while(queue.commands.size()<image.command_count) {
        const auto count=reader.bit()?reader.bits(16)+1:1;
        if(count>image.command_count-queue.commands.size()) throw std::runtime_error("SXM Macro run exceeds image");
        const bool extended=reader.bit();
        auto instruction=isa::decode_sxm_stream_operand(
            transpose ? SxmOpcode::LocalTransposeToStream : SxmOpcode::VectorRotate,
            reader.bits(isa::kSxmStreamOperandBits));
        const auto shape=extended?Shape::Single:static_cast<Shape>(reader.bits(2));
        if (!extended && reader.bits(2) != static_cast<unsigned>(IcuInductionTarget::None))
            throw std::runtime_error("SXM macro has invalid induction target");
        IcuMacroSchedule schedule{};
        if(extended) {
            schedule.inner_count=reader.bits(32);schedule.inner_interval=reader.bits(32);
            schedule.inner_stride=static_cast<std::int32_t>(reader.bits(32));
            schedule.outer_count=reader.bits(32);schedule.outer_interval=reader.bits(32);
            schedule.outer_stride=static_cast<std::int32_t>(reader.bits(32));
            schedule.induction_target=static_cast<IcuInductionTarget>(reader.bits(2));
        } else {
            if(shape==Shape::Inner1D || shape==Shape::Full2D) {
                schedule.inner_count=reader.bits(11)+1;schedule.inner_interval=reader.bits(8)+1;
                schedule.inner_stride=read_signed(reader,10);
            }
            if(shape==Shape::Outer1D || shape==Shape::Full2D) {
                schedule.outer_count=reader.bits(9)+1;schedule.outer_interval=reader.bits(15)+1
                    +(schedule.inner_count-1)*schedule.inner_interval;schedule.outer_stride=read_signed(reader,12);
            }
        }
        for(std::size_t i=0;i<count;++i) {
            if(!queue.commands.empty()) {
                auto delta=read_sxm_delta(reader,image);
                if(delta.operand) throw std::runtime_error("SXM Macro operand delta must be zero");
                cycle+=delta.start_cycle;
            }
            schedule.start_cycle=cycle;
            if (schedule.induction_target != IcuInductionTarget::None || schedule.inner_stride || schedule.outer_stride)
                throw std::runtime_error("SXM macro has invalid induction");
            (void)IcuActiveMacroContextCodec256<SxmInstruction>::pack_initial(schedule,instruction);
            queue.commands.push_back(encode_macro_schedule_command(encode_sxm_command(instruction),schedule));
        }
    }
    if(reader.remaining()) throw std::runtime_error("SXM Macro image has trailing bits");
    return queue;
}


} // namespace

std::uint32_t encode_icu_queue_control(const IcuQueueControl& control)
{
    if (control.command_count > kIcuQueueControlMaxCommandCount)
        throw std::invalid_argument(
            "ICU queue command count does not fit the 24-bit control field");
    const auto mode = static_cast<std::uint32_t>(control.mode);
    if (mode >= (std::uint32_t{1} << kIcuQueueControlModeBits))
        throw std::invalid_argument("ICU queue mode does not fit the control word");
    return (control.valid ? std::uint32_t{1} << kIcuQueueControlValidBit : 0) |
           (control.enable ? std::uint32_t{1} << kIcuQueueControlEnableBit : 0) |
           (mode << kIcuQueueControlModeShift) |
           (control.command_count << kIcuQueueControlCommandCountShift);
}

IcuQueueControl decode_icu_queue_control(std::uint32_t word)
{
    constexpr auto usedBits = kIcuQueueControlCommandCountShift +
                              kIcuQueueControlCommandCountBits;
    constexpr auto reservedMask = ~((std::uint32_t{1} << usedBits) - 1);
    if ((word & reservedMask) != 0)
        throw std::invalid_argument(
            "ICU queue control word has non-zero reserved bits");
    return {
        (word & (std::uint32_t{1} << kIcuQueueControlValidBit)) != 0,
        (word & (std::uint32_t{1} << kIcuQueueControlEnableBit)) != 0,
        static_cast<IcuQueueMode>(
            (word >> kIcuQueueControlModeShift) &
            ((std::uint32_t{1} << kIcuQueueControlModeBits) - 1)),
        (word >> kIcuQueueControlCommandCountShift) &
            kIcuQueueControlMaxCommandCount,
    };
}

MemMacroBitstream encode_mem_macro_bitstream(const QueueProgram& queue)
{
    if (queue.kind != QueueKind::Mem)
        throw std::invalid_argument("MEM Macro bitstream requires a MEM queue");
    if (queue.commands.size() > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("MEM Macro queue is too large");

    std::vector<MacroRecord> records;
    records.reserve(queue.commands.size());
    for (const auto& command : queue.commands) {
        auto record = decode_record(command);
        static_cast<void>(
            IcuActiveMacroContextCodec256<MemInstruction>::pack_initial(
                record.schedule, record.instruction));
        records.push_back(std::move(record));
    }

    MemMacroBitstream image;
    image.command_count = static_cast<std::uint32_t>(records.size());
    image.stats.command_count = records.size();
    if (records.empty())
        return image;

    std::map<std::pair<std::uint32_t, std::int32_t>, std::size_t> frequencies;
    for (std::size_t i = 1; i < records.size(); ++i) {
        const auto& previous = records[i - 1].schedule;
        const auto previousEnd = previous.start_cycle
            + (previous.inner_count - 1) * previous.inner_interval
            + (previous.outer_count - 1) * previous.outer_interval;
        if (records[i].schedule.start_cycle <= previousEnd)
            throw std::invalid_argument(
                "MEM Macro executions overlap on one ICU queue");
        const auto startDelta = records[i].schedule.start_cycle -
                                records[i - 1].schedule.start_cycle;
        const auto addressDelta =
            static_cast<std::int64_t>(records[i].instruction.address) -
            static_cast<std::int64_t>(records[i - 1].instruction.address);
        if (startDelta > std::numeric_limits<std::uint32_t>::max() ||
            !fits_signed(addressDelta, 32))
            throw std::invalid_argument(
                "MEM Macro transition exceeds the wide escape");
        MemMacroDelta delta{static_cast<std::uint32_t>(startDelta),
                            static_cast<std::int32_t>(addressDelta)};
        if (compact_delta(delta))
            ++frequencies[{delta.start_cycle, delta.address}];
    }
    std::vector<std::pair<std::pair<std::uint32_t, std::int32_t>, std::size_t>>
        ranked(frequencies.begin(), frequencies.end());
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second)
            return a.second > b.second;
        return a.first < b.first;
    });
    image.delta_count = static_cast<std::uint8_t>(
        std::min(ranked.size(), kMemMacroDeltaDictionarySize));
    for (std::size_t i = 0; i < image.delta_count; ++i)
        image.deltas[i] = {ranked[i].first.first, ranked[i].first.second};
    // Three bits select how many of the seven queue-local decoder registers
    // are initialized; the entries themselves use the compact 22+14 form.
    image.stats.dictionary_bits =
        3 +
        image.delta_count * (kCompactStartDeltaBits + kCompactAddressDeltaBits);

    BitWriter writer;
    writer.bits(records.front().schedule.start_cycle, 32);
    if (!fits_unsigned(records.front().instruction.address, kMemAddressBits))
        throw std::invalid_argument(
            "first MEM Macro address does not fit physical SRAM address");
    writer.bits(records.front().instruction.address, kMemAddressBits);

    std::size_t begin = 0;
    while (begin < records.size()) {
        std::size_t end = begin + 1;
        while (end < records.size() && end - begin < 65536 &&
               same_template(records[begin], records[end]))
            ++end;
        const auto runLength = end - begin;
        writer.bit(runLength != 1);
        if (runLength != 1)
            writer.bits(runLength - 1, 16);
        write_template(writer, records[begin], image.stats);
        ++image.stats.run_count;
        for (std::size_t i = begin; i < end; ++i) {
            if (i == 0)
                continue;
            const auto startDelta = records[i].schedule.start_cycle -
                                    records[i - 1].schedule.start_cycle;
            const auto addressDelta =
                static_cast<std::int64_t>(records[i].instruction.address) -
                static_cast<std::int64_t>(records[i - 1].instruction.address);
            write_delta(writer,
                        {static_cast<std::uint32_t>(startDelta),
                         static_cast<std::int32_t>(addressDelta)},
                        image, image.stats);
        }
        begin = end;
    }
    image.bit_count = writer.size();
    image.stats.stream_bits = image.bit_count;
    image.bytes = writer.take();
    return image;
}

// Do not fold across operations or different streams. A candidate must
// improve the complete queue image after dictionary and word rounding.
MemMacroBitstream physical_mem_image(const QueueProgram& queue, bool preserve_record_indices)
{
    auto best = encode_mem_macro_bitstream(queue);
    if (preserve_record_indices || queue.commands.size() < 2) return best;
    auto cost = [](const MemMacroBitstream& image) {
        const auto words = 1 + (image.stats.physical_bits()+95)/96;
        return std::tuple{(words*12+31)/32, words, image.command_count};
    };
    auto fold = [](const QueueProgram& input, bool flatten) {
        QueueProgram result{QueueKind::Mem,input.index};
        for (std::size_t i = 0; i < input.commands.size();) {
            auto first = decode_record(input.commands[i]);
            auto& s = first.schedule;
            auto end = i+1;
            if (s.outer_count == 1 && compact_template(first) &&
                !is_diagonal_mem_access(first.instruction.opcode) && end < input.commands.size()) {
                const auto second = decode_record(input.commands[end]);
                const auto dt = second.schedule.start_cycle - s.start_cycle;
                const auto da = std::int64_t(second.instruction.address)-first.instruction.address;
                const auto n = s.inner_count;
                const bool linear = dt == n*s.inner_interval && da == std::int64_t(n)*s.inner_stride;
                const auto limit = flatten ? 2048/n : 512;
                if (!flatten || linear) {
                    while (end < input.commands.size() && end-i < limit) {
                        const auto current = decode_record(input.commands[end]);
                        if (!same_template(first,current) ||
                            current.schedule.start_cycle-s.start_cycle != (end-i)*dt ||
                            std::int64_t(current.instruction.address)-first.instruction.address
                                != std::int64_t(end-i)*da) break;
                        ++end;
                    }
                }
                if (end > i+1) {
                    if (flatten) s.inner_count *= end-i;
                    else {
                        s.outer_count = end-i;
                        s.outer_interval = dt;
                        s.outer_stride = da;
                    }
                    if (!compact_schedule(s)) end = i+1;
                }
            }
            result.commands.push_back(end == i+1 ? input.commands[i] : make_command(first));
            i = end;
        }
        return result;
    };
    const auto consider = [&](const QueueProgram& candidate) {
        if (candidate.commands.size() >= queue.commands.size()) return;
        auto encoded = encode_mem_macro_bitstream(candidate);
        if (cost(encoded) < cost(best)) best = std::move(encoded);
    };
    const auto flat = fold(queue,true);
    consider(flat);
    consider(fold(queue,false));
    if (flat.commands.size() < queue.commands.size()) consider(fold(flat,false));
    return best;
}

QueueProgram decode_mem_macro_bitstream(const MemMacroBitstream& image,
                                        std::size_t queue_index)
{
    if (image.version != kMemMacroBitstreamVersion)
        throw std::invalid_argument("unsupported MEM Macro bitstream version");
    if (image.delta_count > image.deltas.size())
        throw std::invalid_argument("invalid MEM Macro delta dictionary size");
    QueueProgram queue{QueueKind::Mem, queue_index, {}};
    queue.commands.reserve(image.command_count);
    if (image.command_count == 0) {
        if (image.bit_count != 0)
            throw std::invalid_argument(
                "empty MEM Macro image has payload bits");
        return queue;
    }

    BitReader reader(image.bytes, image.bit_count);
    std::uint64_t start = reader.bits(32);
    std::int64_t address = reader.bits(kMemAddressBits);
    while (queue.commands.size() < image.command_count) {
        const auto longRun = reader.bit();
        const auto runLength = longRun ? reader.bits(16) + 1 : 1;
        if (runLength > image.command_count - queue.commands.size())
            throw std::runtime_error(
                "MEM Macro run exceeds declared command count");
        const auto templ = read_template(reader);
        for (std::uint64_t offset = 0; offset < runLength; ++offset) {
            if (!queue.commands.empty()) {
                const auto delta = read_delta(reader, image);
                start += delta.start_cycle;
                address += delta.address;
            }
            if (start > std::numeric_limits<std::uint32_t>::max() ||
                address < 0 || !fits_unsigned(address, kMemAddressBits))
                throw std::runtime_error(
                    "decoded MEM Macro state is out of range");
            auto record = templ;
            record.schedule.start_cycle = start;
            record.instruction.address = static_cast<std::size_t>(address);
            queue.commands.push_back(make_command(record));
        }
    }
    if (reader.remaining() != 0)
        throw std::runtime_error("MEM Macro bitstream has trailing bits");
    return queue;
}

SxmMacroBitstream encode_sxm_macro_bitstream(const QueueProgram& queue)
{
    if (is_sxm_macro_kind(queue.kind))
        return encode_sxm_macro_bitstream_impl(queue);
    throw std::invalid_argument("native MXM requires NMX2 images");
}

QueueProgram decode_sxm_macro_bitstream(const SxmMacroBitstream& image,
                                        std::size_t queue_index)
{
    if (is_sxm_macro_kind(image.kind))
        return decode_sxm_macro_bitstream_impl(image,queue_index);
    throw std::invalid_argument("incompatible legacy SXM macro image");
}

namespace {

bool raw_bit(const std::vector<std::uint8_t>& bytes, std::uint64_t position)
{
    return ((bytes.at(static_cast<std::size_t>(position / 8)) >>
             (position & 7u)) &
            1u) != 0;
}

void append_raw_bits(BitWriter& writer,
                     const std::vector<std::uint8_t>& bytes,
                     std::uint64_t bitCount)
{
    if (bitCount > static_cast<std::uint64_t>(bytes.size()) * 8)
        throw std::invalid_argument(
            "Macro body bit count exceeds its software byte payload");
    for (std::uint64_t bit = 0; bit < bitCount; ++bit)
        writer.bit(raw_bit(bytes, bit));
}

void validate_packed_image(const PackedMacroImemImage& image,
                           std::uint32_t expectedWordBits)
{
    if (image.word_bits != expectedWordBits)
        throw std::invalid_argument("Macro i-MEM image has the wrong word width");
    if (image.bytes.size() * 8 % expectedWordBits != 0)
        throw std::invalid_argument(
            "Macro i-MEM image is not padded to a complete physical word");
    const auto storageBits = static_cast<std::uint64_t>(image.bytes.size()) * 8;
    if (image.software_valid_bit_length < expectedWordBits ||
        image.software_valid_bit_length > storageBits)
        throw std::invalid_argument(
            "Macro i-MEM software bit length is outside the physical image");
    for (std::uint64_t bit = image.software_valid_bit_length;
         bit < storageBits; ++bit) {
        if (raw_bit(image.bytes, bit))
            throw std::invalid_argument(
                "Macro i-MEM final word has non-zero padding bits");
    }
}

IcuQueueControl read_control_word(BitReader& reader, std::uint32_t wordBits)
{
    const auto control = decode_icu_queue_control(
        static_cast<std::uint32_t>(reader.bits(32)));
    for (std::uint32_t bit = 32; bit < wordBits; ++bit) {
        if (reader.bit())
            throw std::invalid_argument(
                "Macro i-MEM control word has non-zero upper reserved bits");
    }
    if (!control.valid)
        throw std::invalid_argument("Macro i-MEM queue is not valid");
    if (control.mode != IcuQueueMode::Macro)
        throw std::invalid_argument("Macro i-MEM queue has a non-Macro mode");
    return control;
}

void finish_packed_image(BitWriter& writer,
                         std::uint32_t wordBits,
                         PackedMacroImemImage& result)
{
    result.word_bits = wordBits;
    result.software_valid_bit_length = writer.size();
    while (writer.size() % wordBits != 0)
        writer.bit(false);
    result.bytes = writer.take();
}

} // namespace

PackedMacroImemImage pack_mem_macro_imem(const MemMacroBitstream& image,
                                         bool enable,
                                         bool valid)
{
    if (image.command_count > kIcuQueueControlMaxCommandCount)
        throw std::invalid_argument(
            "MEM Macro command count does not fit the physical control word");
    if (image.delta_count > image.deltas.size())
        throw std::invalid_argument("invalid MEM Macro delta dictionary size");
    if (image.command_count == 0 &&
        (image.delta_count != 0 || image.bit_count != 0))
        throw std::invalid_argument("empty MEM Macro image has a payload");

    BitWriter writer;
    writer.bits(encode_icu_queue_control(
                    {valid, enable, IcuQueueMode::Macro, image.command_count}),
                32);
    writer.bits(0, kMemIcuImemWordBits - 32);
    if (image.command_count != 0) {
        writer.bits(image.delta_count, 3);
        for (std::size_t i = 0; i < image.delta_count; ++i) {
            writer.bits(image.deltas[i].start_cycle,
                        kCompactStartDeltaBits);
            write_signed(writer, image.deltas[i].address,
                         kCompactAddressDeltaBits);
        }
        append_raw_bits(writer, image.bytes, image.bit_count);
    }

    PackedMacroImemImage result;
    finish_packed_image(writer, kMemIcuImemWordBits, result);
    return result;
}

QueueProgram decode_mem_macro_imem(const PackedMacroImemImage& packed,
                                   std::size_t queue_index)
{
    validate_packed_image(packed, kMemIcuImemWordBits);
    BitReader reader(packed.bytes, packed.software_valid_bit_length);
    const auto control = read_control_word(reader, kMemIcuImemWordBits);

    MemMacroBitstream image;
    image.command_count = control.command_count;
    if (image.command_count != 0) {
        image.delta_count = static_cast<std::uint8_t>(reader.bits(3));
        if (image.delta_count > image.deltas.size())
            throw std::invalid_argument(
                "invalid MEM Macro inline dictionary size");
        for (std::size_t i = 0; i < image.delta_count; ++i) {
            image.deltas[i].start_cycle =
                static_cast<std::uint32_t>(reader.bits(kCompactStartDeltaBits));
            image.deltas[i].address = static_cast<std::int32_t>(
                read_signed(reader, kCompactAddressDeltaBits));
        }
        BitWriter body;
        image.bit_count = reader.remaining();
        while (reader.remaining() != 0)
            body.bit(reader.bit());
        image.bytes = body.take();
    } else if (reader.remaining() != 0) {
        throw std::invalid_argument("empty MEM Macro i-MEM has payload bits");
    }
    return decode_mem_macro_bitstream(image, queue_index);
}

PackedMacroImemImage pack_sxm_macro_imem(const SxmMacroBitstream& image,
                                         bool enable,
                                         bool valid)
{
    constexpr auto wordBits = hw::kIcuSxmInstructionBits;
    if (image.command_count > kIcuQueueControlMaxCommandCount)
        throw std::invalid_argument(
            "SXM Macro command count does not fit the physical control word");
    if (!is_sxm_macro_kind(image.kind))
        throw std::invalid_argument("invalid SXM Macro queue kind");
    if (image.delta_count > image.deltas.size())
        throw std::invalid_argument("invalid SXM Macro delta dictionary size");
    if (image.command_count == 0 &&
        (image.delta_count != 0 || image.bit_count != 0))
        throw std::invalid_argument("empty SXM Macro image has a payload");

    BitWriter writer;
    writer.bits(encode_icu_queue_control(
                    {valid, enable, IcuQueueMode::Macro, image.command_count}),
                32);
    writer.bits(0, wordBits - 32);
    if (image.command_count != 0) {
        writer.bits(image.delta_count, 3);
        for (std::size_t i = 0; i < image.delta_count; ++i) {
            writer.bits(image.deltas[i].start_cycle,
                        kCompactStartDeltaBits);
            write_signed(writer, image.deltas[i].operand,
                         kCompactAddressDeltaBits);
        }
        append_raw_bits(writer, image.bytes, image.bit_count);
    }

    PackedMacroImemImage result;
    finish_packed_image(writer, wordBits, result);
    return result;
}

QueueProgram decode_sxm_macro_imem(const PackedMacroImemImage& packed,
                                   QueueKind kind,
                                   std::size_t queue_index)
{
    if (!is_sxm_macro_kind(kind))
        throw std::invalid_argument("invalid SXM Macro queue kind");
    constexpr auto wordBits = hw::kIcuSxmInstructionBits;
    validate_packed_image(packed, wordBits);
    BitReader reader(packed.bytes, packed.software_valid_bit_length);
    const auto control = read_control_word(reader, wordBits);

    SxmMacroBitstream image;
    image.kind = kind;
    image.command_count = control.command_count;
    if (image.command_count != 0) {
        image.delta_count = static_cast<std::uint8_t>(reader.bits(3));
        if (image.delta_count > image.deltas.size())
            throw std::invalid_argument(
                "invalid SXM Macro inline dictionary size");
        for (std::size_t i = 0; i < image.delta_count; ++i) {
            image.deltas[i].start_cycle =
                static_cast<std::uint32_t>(reader.bits(kCompactStartDeltaBits));
            image.deltas[i].operand = static_cast<std::int32_t>(
                read_signed(reader, kCompactAddressDeltaBits));
        }
        BitWriter body;
        image.bit_count = reader.remaining();
        while (reader.remaining() != 0)
            body.bit(reader.bit());
        image.bytes = body.take();
    } else if (reader.remaining() != 0) {
        throw std::invalid_argument("empty SXM Macro i-MEM has payload bits");
    }
    return decode_sxm_macro_bitstream(image, queue_index);
}

} // namespace ftlpu::software::runtime
