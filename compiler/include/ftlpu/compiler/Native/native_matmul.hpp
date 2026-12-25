#pragma once

#include "ftlpu/mxm/program.hpp"
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ftlpu::compiler::matmul {

// Logical dimensions before padding. A physical panel shifts a complete
// square tile even for the last, partially populated K or N dimension.
struct Shape {
    std::int64_t m, k, n, width;
    Shape(std::int64_t m, std::int64_t k, std::int64_t n, std::int64_t width)
        : m(m), k(k), n(n), width(width) {
        if (m <= 0 || k <= 0 || n <= 0 || width <= 0)
            throw std::invalid_argument("invalid MatMul dimensions");
    }
    std::int64_t k_tiles() const { return 1 + (k - 1) / width; }
    std::int64_t n_tiles() const { return 1 + (n - 1) / width; }
    std::int64_t tile_count() const {
        if (n_tiles() > INT64_MAX / k_tiles())
            throw std::invalid_argument("MatMul tile count overflow");
        return k_tiles() * n_tiles();
    }
    std::int64_t live_k(std::int64_t i) const { return std::min(width, k - i * width); }
    std::int64_t live_n(std::int64_t i) const { return std::min(width, n - i * width); }
    // One N group is striped across all participating hemispheres.
    std::int64_t local_units(std::int64_t sides, std::int64_t units, std::int64_t slots) const {
        if (sides <= 0 || units <= 0 || slots < 0)
            throw std::invalid_argument("invalid MatMul physical topology");
        return std::min({units, 1 + (n_tiles() - 1) / sides, slots});
    }
};

// Both boundaries refer to the entire reduction, even for a partial page.
struct Reduction {
    bool first, last;
    // Subdivide a complete reduction or an already selected K page.
    Reduction part(std::int64_t index, std::int64_t count) const {
        if (index < 0 || index >= count)
            throw std::invalid_argument("invalid MatMul K index");
        return {first && index == 0, last && index + 1 == count};
    }
    rtl::BackendOperation backend() const {
        using Op = rtl::BackendOperation;
        return first ? (last ? Op::DirectOut : Op::Store)
                     : (last ? Op::AccOut : Op::AccStore);
    }
};

// The same slot may represent a fully striped graph weight or a single
// resident plane. Count capacity in *whole physical tiles*, never logical K.
struct WeightLayout {
    Shape shape;
    std::int64_t rows_per_tile;
    explicit WeightLayout(Shape dims, std::int64_t stripes = 1) : shape(dims) {
        if (stripes <= 0 || shape.width % stripes)
            throw std::invalid_argument("projection weight stripe count must divide the MXM width");
        rows_per_tile = shape.width / stripes;
        if (shape.tile_count() > INT64_MAX / rows_per_tile)
            throw std::invalid_argument("MatMul weight layout overflow");
    }
    std::int64_t panel_rows() const { return shape.k_tiles() * rows_per_tile; }
    std::int64_t weight_rows() const { return shape.tile_count() * rows_per_tile; }
    std::int64_t slots(std::int64_t rows) const { return rows / rows_per_tile; }
    std::int64_t panel_capacity(std::int64_t rows, std::int64_t limit = INT64_MAX) const {
        return std::min(rows / panel_rows(), limit);
    }
};

inline constexpr uint32_t backend_offset()
{
    return mxm_backend_offset;
}

// The striped runtime image stores n%stripes in the slice and reverse column
// groups in successive rows. Native Load shifts the last output column first.
struct NativeWeightSweep {
    uint32_t first_beat, rows, interval;
};

inline NativeWeightSweep native_weight_sweep(uint32_t columns, uint32_t stripes, uint32_t stripe)
{
    if (!stripes || columns % stripes || stripe >= stripes || !columns)
        throw std::invalid_argument("invalid native W8 stripe geometry");
    return {stripes - 1 - stripe, columns / stripes, stripes};
}

constexpr unsigned tile = hw::kMxmColumns;
constexpr unsigned distance = hw::kMemGroups + hw::kC2cToSxmStreamRegisterColumns;
// The core produces a result at mxm_first_result_offset. The first SR
// accepts it on the following edge, before the return trip to MEM.
constexpr unsigned result_latency = mxm_first_result_offset - mxm_backend_offset + 1;

struct PanelTiming {
    unsigned load, compute, backend;
};

// Static graphs bind each scale to its weight buffer. A resident INT8
// projection loads one FP32 scale before its first panel and reuses it.
// Raw BF16 has no parameter stream traffic.
enum class Scale { None, TileBf16, ResidentFp32 };

constexpr unsigned run_count(Scale scale) { return 4 + (scale == Scale::TileBf16); }
// One scale parameter and dequantization domain per group of 32 columns.
constexpr unsigned fp8_run_count(unsigned width) {
    return run_count(Scale::TileBf16) + 2 * (width / 32 - 1);
}

struct Launch {
    std::uint32_t parameter_cycle, load_cycle, compute_cycle, tokens;
    std::uint8_t activation_stream;
    bool buffer;
    rtl::BackendOperation backend;
    std::uint16_t accumulator_row;
    bool bf16_output;
    rtl::WeightFormat format;
    Scale scale;
    std::uint32_t interval = 1;
    bool task = false;
};

// Affine runs are available for a single-row expert only. A K stripe
// reduces into one address; an N stripe advances to the next address.
enum class Axis { K, N };
struct Stripe {
    unsigned blocks = 1;
    unsigned step = 1;
    Axis axis = Axis::K;
};

inline void append_parameter(MxmProgram& program, unsigned at, rtl::WeightScaleMode mode, bool buffer)
{
    if (!at) throw std::invalid_argument("invalid MXM parameter cycle");
    program.runs.push_back({MxmStream::Parameter, at, 1, 1,
        rtl::ParamLoadInstruction{mode, rtl::WeightZeroMode::Implicit, buffer}.encode()});
}

// One physical launch for all producers of NMX2. Task templates bind the
// token count and ping-pong buffer at dispatch, never at graph compile time.
inline PanelTiming append(MxmProgram& program, const Launch& t, Stripe stripe = {}, unsigned secondScaleAt = 0)
{
    const auto config = mxm_program_config(program);
    const auto columns = static_cast<std::uint32_t>(config.columns * config.outputs);
    const bool acc = t.backend != rtl::BackendOperation::DirectOut;
    const bool raw = t.format == rtl::WeightFormat::Bf16Direct;
    const bool parameter = t.scale == Scale::TileBf16;
    if ((!raw && t.format != rtl::WeightFormat::Int8 && t.format != rtl::WeightFormat::Fp8E4M3Fn) ||
        raw != (t.scale == Scale::None) ||
        (t.scale == Scale::ResidentFp32 && t.format != rtl::WeightFormat::Int8) ||
        (parameter ? (!t.parameter_cycle || t.parameter_cycle >= t.load_cycle) : t.parameter_cycle != 0))
        throw std::invalid_argument("invalid native MatMul weight/scale binding");
    const auto backend = std::uint64_t(t.compute_cycle) + backend_offset();
    const auto [blocks, step, axis] = stripe;
    const bool affine = blocks > 1;
    const bool reduce = affine && axis == Axis::K;
    if (!blocks || (!affine && step != 1) ||
        (affine && (!t.task || !raw || t.tokens != 1 || t.accumulator_row || step < columns ||
                    (reduce && t.backend != rtl::BackendOperation::Store) ||
                    (!reduce && blocks > config.accumulator_depth) ||
                    backend + std::uint64_t(blocks - 1) * step > UINT32_MAX)))
        throw std::invalid_argument("invalid native MatMul single-row stripe");
    // A repeated Dequant run owns its stream until its last issue.
    // Gapped panels require a run per panel. Repeating by column would
    // interleave several different runs on one queue.
    const auto sweeps = blocks;
    if (secondScaleAt && (t.task || affine || !parameter || t.format!=rtl::WeightFormat::Int8 ||
                          secondScaleAt<=columns/2 || secondScaleAt>=columns ||
                          t.load_cycle-t.parameter_cycle!=1))
        throw std::invalid_argument("invalid native W8 dequant scale transition");
    const bool grouped = parameter && t.format==rtl::WeightFormat::Fp8E4M3Fn && columns>32;
    if (grouped && (columns%32 || t.task || t.load_cycle-t.parameter_cycle!=1))
        throw std::invalid_argument("invalid native FP8 scale cadence");
    const auto extra = (grouped ? fp8_run_count(columns)-run_count(t.scale) : 0) + (secondScaleAt ? 2 : 0) + sweeps - 1 + (reduce ? std::min(2u, blocks - 1) : 0);
    if (program.runs.size() + run_count(t.scale) + extra > kMxmProgramMaxRuns)
        throw std::invalid_argument("native MXM program capacity/stream");
    if (!t.load_cycle || !t.tokens || !t.interval ||
        std::uint64_t(t.load_cycle) + columns + (raw ? rtl::Config::bf16_direct_stages - 1 : 0) > t.compute_cycle ||
        backend > UINT32_MAX || std::uint64_t(t.tokens - 1) * t.interval > UINT32_MAX - backend ||
        (acc && std::uint64_t(t.accumulator_row) + t.tokens > config.accumulator_depth) ||
        t.activation_stream >= 64 || t.activation_stream % 32 == 31)
        throw std::invalid_argument("native MatMul exceeds issue window, activation pair or accumulator rows");
    const auto load = rtl::LoadInstruction{t.buffer, false}.encode();
    const auto dequant = rtl::DequantInstruction{t.format, parameter && t.buffer}.encode();
    const auto compute = rtl::ComputeInstruction{t.activation_stream, t.buffer}.encode();
    const auto word = rtl::BackendInstruction{t.backend, t.accumulator_row, t.bf16_output}.encode(config);
    if (parameter && !grouped) append_parameter(program, t.parameter_cycle, rtl::WeightScaleMode::Bf16, t.buffer);
    const auto at = static_cast<std::uint32_t>(backend);
    const auto count = affine ? blocks : t.tokens;
    const auto period = affine ? step : t.interval;
    const bool dynamic = t.task && !affine;
    const auto sweep = [&](unsigned i) -> MxmCommandRun {
        return {MxmStream::Dequant, t.load_cycle + i * step, columns, 1, dequant};
    };
    auto& runs = program.runs;
    runs.push_back({MxmStream::Load, t.load_cycle, blocks, step, load, 0, false, t.task});
    if (grouped) {
        // One continuous shift. Load the inactive bank one beat before
        // every group, including the transition between physical tiles.
        for (unsigned j=0;j<columns/32;++j) {
            const bool bank=(j&1) ^ ((columns/32)%2 && t.buffer);
            append_parameter(program,t.parameter_cycle+j*32,rtl::WeightScaleMode::Bf16,bank);
            runs.push_back({MxmStream::Dequant,t.load_cycle+j*32,32,1,
                            rtl::DequantInstruction{t.format,bank}.encode()});
        }
    } else if (secondScaleAt) {
        // Load is continuous. Only the parameter bank changes at the
        // quantization boundary, in decreasing logical column order.
        append_parameter(program,t.parameter_cycle+columns/2,rtl::WeightScaleMode::Bf16,!t.buffer);
        runs.push_back({MxmStream::Dequant,t.load_cycle,secondScaleAt,1,dequant});
        runs.push_back({MxmStream::Dequant,t.load_cycle+secondScaleAt,columns-secondScaleAt,1,
                        rtl::DequantInstruction{t.format,!t.buffer}.encode()});
    } else runs.push_back(sweep(0));
    runs.push_back({MxmStream::Compute, t.compute_cycle, count, period, compute, 0, dynamic, t.task});
    runs.push_back({MxmStream::Backend, at, reduce ? 1u : count, reduce ? t.interval : period,
                    word, acc || affine ? 1 : 0, dynamic});
    if (reduce) {
        const auto emit = [&](unsigned i, unsigned repeat, unsigned interval) {
            const auto part = Reduction{true, true}.part(i, blocks);
            const auto out = rtl::BackendInstruction{part.backend(), 0, part.last}.encode(config);
            runs.push_back({MxmStream::Backend, at + i * step, repeat, interval, out});
        };
        if (blocks > 2) emit(1, blocks - 2, step);
        emit(blocks - 1, 1, 1);
    }
    for (unsigned i = 1; i < sweeps; ++i) runs.push_back(sweep(i));
    return {t.load_cycle, t.compute_cycle, at};
}

// A caller-owned MEM binding does not change the first legal compute edge.
inline constexpr unsigned panel_lead(rtl::WeightFormat format)
{
    return tile + (format == rtl::WeightFormat::Bf16Direct
        ? rtl::Config::bf16_direct_stages : rtl::Config::dequant_stages) - 1;
}

// A load occupies the weight stream for one panel. Each row reads one
// activation pair and writes an independent ACC address. Successive panels
// alternate buffers, while a per-tensor FP32 scale remains in parameter 0.
// The load and compute wavefronts have equal hop delays on every array row.
struct ResidentTimeline {
    uint32_t next_load, next_compute = 0;
    uint32_t available[2]{};
    bool buffer = false;
    bool ping_pong = true;
    uint8_t activation_stream = 8;
    uint32_t write_start = 0, write_rows = 0, write_base = 0;

    Launch next(uint32_t rows, rtl::WeightFormat format, Reduction reduction, bool bf16,
                uint32_t accumulator = 0) {
        if (accumulator > UINT16_MAX)
            throw std::invalid_argument("ACC base cannot be encoded");
        const bool raw = format == rtl::WeightFormat::Bf16Direct;
        // available[] is a supercell edge. Load enters the direct or
        // dequant path first. Both waves visit every supercell with the
        // same skew, so the first new weight may arrive on the edge just
        // after the last activation read of this bank.
        const auto delay = panel_lead(format) - tile;
        const uint32_t first = available[buffer] > delay ? available[buffer] - delay : 0;
        const auto load = std::max(next_load, first);
        uint64_t compute = std::max<uint64_t>(next_compute, uint64_t(load) + panel_lead(format));
        // The backend reads one ACC row per cycle and writes it back after
        // read_to_write. Buffer reuse can shift a partial M stripe by an odd
        // number of beats. During an overlap both sweeps advance together:
        // compare their banks at the first read, then take the first free phase.
        while (!reduction.first && compute < uint64_t(write_start) + write_rows &&
               (write_base + compute - write_start) % rtl::Config::accumulator_banks ==
                   accumulator % rtl::Config::accumulator_banks)
            ++compute;
        if (!rows || compute + rows + backend_offset() + result_latency + distance > UINT32_MAX)
            throw std::invalid_argument("resident MXM timeline overflow");
        const auto ready = uint32_t(compute);
        write_start = ready + rtl::Config::read_to_write;
        write_rows = reduction.last ? 0 : rows;
        write_base = accumulator;
        // Retain the buffer until its last read. The RCU must retire the
        // preceding load before accepting another on this weight port.
        available[buffer] = ready + rows;
        next_load = load + tile;
        next_compute = ready + std::max(rows, uint32_t(rtl::Config::read_to_write + 1));
        const bool selected = buffer;
        buffer = ping_pong && !buffer;
        return {0,load,ready,rows,activation_stream,selected,reduction.backend(),uint16_t(accumulator),bf16 && reduction.last,
                format,raw ? Scale::None : Scale::ResidentFp32};
    }
};

inline PanelTiming append_panel(MxmProgram& program, unsigned load, unsigned rows,
                                unsigned interval, rtl::WeightFormat format,
                                Reduction reduction, bool bf16, bool task = false,
                                std::uint16_t accumulator = 0, Stripe stripe = {})
{
    const auto lead = panel_lead(format);
    return append(program, {0, load, load + lead, rows, 8, false, reduction.backend(),
        accumulator, bf16 && reduction.last, format,
        format == rtl::WeightFormat::Bf16Direct ? Scale::None : Scale::ResidentFp32,
        interval, task}, stripe);
}

inline PanelTiming append_single_row_stripe(MxmProgram& program, unsigned load, unsigned step,
                                            unsigned blocks, Axis axis, Reduction reduction)
{
    if (blocks < 2) throw std::invalid_argument("native stripe requires multiple blocks");
    return append_panel(program, load, 1, 1, rtl::WeightFormat::Bf16Direct,
                        axis == Axis::N ? reduction : Reduction{true, false}, true, true, 0,
                        {blocks, step, axis});
}

} // namespace ftlpu::compiler::matmul
