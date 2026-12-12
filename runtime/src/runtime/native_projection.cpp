#include "ftlpu/software/runtime/native_ffn.hpp"
#include "ftlpu/software/runtime/native_projection.hpp"
#include "ftlpu/software/runtime/stream_timing.hpp"
#include "ftlpu/software/runtime/vxm_top512_program.hpp"
#include "ftlpu/system/tsp_slice_system.hpp"
#include "nmx2_panel.hpp"
#include "native_swiglu.hpp"
#include <cmath>

namespace ftlpu::software::runtime {
namespace {
using U = std::uint32_t;
using nmx2::tile;
static_assert(hw::kMxmRows == tile && hw::kMxmColumns == tile);

void check_placement(ProjectionPlacement p, U bytes, U rows)
{
    if (p.bank >= hw::kMemBanksPerSlice || p.slice > hw::kMemSliceColumns - bytes ||
        rows > hw::kSramDepthRows || p.row > hw::kSramDepthRows - rows)
        throw std::invalid_argument("NMX2 projection exceeds resident SRAM");
}

BinaryBinding matrix(ProjectionPlacement p, U rows, U columns, U words, U bytes,
                     const char* role, BindingLayout layout)
{
    BinaryBinding b;
    b.name = b.role = role;
    b.element_type = bytes == 1 ? BindingElementType::I8 : bytes == 2 ? BindingElementType::BF16 : BindingElementType::F32;
    b.shape = {rows, columns};
    b.layout = layout;
    b.hemisphere_mask = 2;
    b.bank = static_cast<std::uint16_t>(p.bank);
    b.base_row = p.row;
    b.instruction_count = words;
    b.address_stride = 1;
    b.byte_size = std::uint64_t(rows) * columns * bytes;
    for (U i = 0; i < bytes; ++i)
        b.slices.push_back(static_cast<std::uint16_t>(p.slice + i));
    return b;
}

void validate_projection(const NativeProjection& spec)
{
    if (spec.m <= 0 || spec.k <= 0 || spec.n <= 0 || spec.k % tile)
        throw std::invalid_argument("NMX2 requires positive M,K,N and K divisible by 32");
    if (spec.m > std::int64_t(rtl::Config{}.accumulator_depth) ||
        spec.k > std::int64_t(hw::kSramDepthRows) || spec.n > std::int64_t(hw::kSramDepthRows))
        throw std::invalid_argument("NMX2 projection exceeds resident accumulator or SRAM capacity");
    const U m = static_cast<U>(spec.m), k = static_cast<U>(spec.k), n = static_cast<U>(spec.n);
    const U blocks = k / tile, groups = (n + tile - 1) / tile;
    const U bytes = spec.bf16_output ? 2 : 4;
    const auto x = spec.activation, w = spec.weight, y = spec.result;
    const U weight_bytes = spec.int8_weight ? 1 : 2;
    if (!std::isfinite(spec.rhs_scale) || spec.rhs_scale <= 0)
        throw std::invalid_argument("NMX2 requires a finite positive rhs_scale");
    if (!spec.int8_weight && spec.rhs_scale != 1.0f)
        throw std::invalid_argument("NMX2 BF16 direct weights require unit rhs_scale");
    check_placement(x, 2, blocks * m);
    check_placement(w, weight_bytes, groups * k);
    check_placement(y, bytes, groups * m);
    // Each plane has its own MEM queue. Sharing one would require merging
    // its read and write runs and proving address lifetimes.
    const auto conflict = [](ProjectionPlacement a, U na, ProjectionPlacement b, U nb) {
        return a.bank == b.bank && a.slice < b.slice + nb && b.slice < a.slice + na;
    };
    if (spec.int8_weight) {
        check_placement(spec.scale, 4, 1);
        if (conflict(spec.scale, 4, x, 2) || conflict(spec.scale, 4, w, 1) ||
            conflict(spec.scale, 4, y, bytes))
            throw std::invalid_argument("NMX2 scale aliases a data queue");
    }
    if (conflict(x, 2, w, weight_bytes) || conflict(x, 2, y, bytes) || conflict(w, weight_bytes, y, bytes))
        throw std::invalid_argument("NMX2 projection requires distinct MEM queues");
}

U append_projection(BinaryProgram& program, MxmProgram& mxm, const NativeProjection& spec,
                    U load, U first, U groups)
{
    using nmx2::distance;
    const U m = static_cast<U>(spec.m), k = static_cast<U>(spec.k);
    const U blocks = k / tile, bytes = spec.bf16_output ? 2 : 4;
    const U weight_bytes = spec.int8_weight ? 1 : 2;
    const auto x = spec.activation, w = spec.weight, y = spec.result;
    const auto emit = [&](U slice, U bank, MemInstruction op, U cycle, U count, U interval) {
        vxm512::emit(program, QueueKind::Mem, InstructionControlUnit::mem_queue(Hemisphere::West, slice, bank),
                     vxm512::mem_cmd(op), {cycle, count, interval, 1, 1, 1, 0, IcuInductionTarget::MemAddress});
    };
    // Reuse each weight panel across M rows. Backend address induction keeps
    // each row's FP32 partial sum resident until its final K panel.
    constexpr U interval = 32;
    if (spec.int8_weight) {
        // The per-tensor parameter is resident across all N and K panels.
        const U at = load - 4;
        mxm.runs.push_back({MxmStream::Parameter, at, 1, 1,
                            rtl::ParamLoadInstruction{rtl::WeightScaleMode::Fp32}.encode()});
        for (U b = 0; b < 4; ++b) {
            const auto slice = spec.scale.slice + b;
            emit(slice, spec.scale.bank, MemInstruction::Read(spec.scale.row,
                 StreamId::East(mxm.parameter_streams[b])).with_delay3(),
                 at - distance + slice / hw::kMemSlicesPerGroup, 1, 1);
        }
    }
    for (U g = first; g < first + groups; ++g) {
        for (U block = 0; block < blocks; ++block) {
            const bool last = block + 1 == blocks;
            using Op = rtl::BackendOperation;
            const auto op = block == 0 ? (last ? Op::DirectOut : Op::Store)
                                       : (last ? Op::AccOut : Op::AccStore);
            const auto panel = nmx2::append_panel(mxm, load, m, interval,
                spec.int8_weight ? rtl::WeightFormat::Int8 : rtl::WeightFormat::Bf16Direct,
                op, last && spec.bf16_output);
            for (U b = 0; b < weight_bytes; ++b) {
                const U stream = spec.int8_weight ? mxm.weight_q_stream :
                                 b ? rtl::Config::raw_weight_hi : rtl::Config::raw_weight_lo;
                emit(w.slice + b, w.bank, MemInstruction::Read(w.row + g * k + block * tile,
                     StreamId::East(stream)).with_delay3(),
                     load - distance + (w.slice + b) / hw::kMemSlicesPerGroup, tile, 1);
            }
            for (U b = 0; b < 2; ++b) {
                emit(x.slice + b, x.bank, MemInstruction::Read(x.row + block * m,
                     StreamId::East(8 + b)).with_delay3(),
                     panel.compute - distance + (x.slice + b) / hw::kMemSlicesPerGroup, m, interval);
            }
            if (last) {
                for (U b = 0; b < bytes; ++b)
                    emit(y.slice + b, y.bank, MemInstruction::Write(y.row + g * m, StreamId::West(16 + b)),
                         panel.backend + nmx2::result_latency + distance - (y.slice + b) / hw::kMemSlicesPerGroup, m, interval);
            }
            load = panel.backend + m * interval + tile;
        }
    }
    return load;
}

void bind_weight(BinaryProgram& program, const NativeProjection& spec, U index,
                 const char* name, const char* scale_name)
{
    using Layout = BindingLayout;
    const U k = static_cast<U>(spec.k), n = static_cast<U>(spec.n);
    const U rows = ((n + tile - 1) / tile) * k;
    const U bytes = spec.int8_weight ? 1 : 2;
    auto weight = spec.rhs_transposed
        ? matrix(spec.weight, n, k, rows, bytes, name,
                 spec.int8_weight ? Layout::Nmx2Int8WeightNK : Layout::Nmx2Bf16WeightNK)
        : matrix(spec.weight, k, n, rows, bytes, name,
                 spec.int8_weight ? Layout::Nmx2Int8WeightKN : Layout::Nmx2Bf16WeightKN);
    weight.index = index;
    program.bindings.push_back(std::move(weight));
    if (spec.int8_weight) {
        auto scale = matrix(spec.scale, 1, 1, 1, 4, scale_name, Layout::Fp32ScalarBroadcastPlanar);
        scale.index = index - 1;
        scale.access = BindingAccess::Internal;
        scale.initializer = BindingInitializer::F32Splat;
        scale.scalar_f32 = spec.rhs_scale;
        program.bindings.push_back(std::move(scale));
    }
}

void bind_input(BinaryProgram& program, const NativeProjection& spec)
{
    const U m = static_cast<U>(spec.m), k = static_cast<U>(spec.k);
    program.bindings.push_back(matrix(spec.activation, m, k, (k / tile) * m, 2,
                                      "activation", BindingLayout::Fp16PairPlanar));
}

void bind_result(BinaryProgram& program, const NativeProjection& spec)
{
    const U m = static_cast<U>(spec.m), n = static_cast<U>(spec.n);
    auto result = matrix(spec.result, m, n, ((n + tile - 1) / tile) * m,
        spec.bf16_output ? 2 : 4, "result",
        spec.bf16_output ? BindingLayout::Fp16PairPlanar : BindingLayout::Fp32QuadPlanar);
    result.access = BindingAccess::Output;
    result.ready_cycle = program.max_cycle;
    program.bindings.push_back(std::move(result));
}

constexpr ProjectionPlacement gate_result{32, 0, 0}, up_result{36, 0, 0};
constexpr ProjectionPlacement hidden{48, 0, 0}, product{40, 0, 0};
constexpr ProjectionPlacement west_zero{20, 0, 0}, east_zero{32, 0, 0};

void bind_zero(BinaryProgram& program, U index, ProjectionPlacement where,
               Hemisphere side, const char* name)
{
    auto zero = matrix(where, 1, tile, 1, 4, name, BindingLayout::Fp32QuadPlanar);
    zero.index = index;
    zero.hemisphere_mask = 1u << static_cast<U>(side);
    zero.access = BindingAccess::Internal;
    zero.initializer = BindingInitializer::Zero;
    program.bindings.push_back(std::move(zero));
}

// West MXM -> upper VXM chain -> East FP32 scratch -> lower VXM cast -> West MXM.
// Both mirrored chains must receive their input beats. Drive the idle half
// from explicit zero planes so repeated invocations never consume stale SRAM.
U append_swiglu(BinaryProgram& program, VxmProgram& vxm, bool bf16,
                U start, U base, U rows)
{
    using namespace nvx1;
    constexpr auto east = Hemisphere::East, west = Hemisphere::West;
    const auto layout = make_configured_stream_layout();
    const auto mem = [&](Hemisphere side, U slice, MemInstruction op, U cycle, bool zero) {
        const auto q = InstructionControlUnit::mem_queue(side, slice, 0);
        vxm512::emit(program, QueueKind::Mem, q, vxm512::mem_cmd(op),
                     {cycle, rows, slot, zero ? 0 : 1, 1, 1, 0, IcuInductionTarget::MemAddress});
    };
    const auto read = [&](Hemisphere side, U slice, U stream, U cycle, bool zero = false) {
        const auto delay = stream_timing::issue_distance(
            layout.mem_ports.output_column(slice, StreamDirection::West), layout.vxm_input.column);
        mem(side, slice, MemInstruction::Read(zero ? 0 : base, StreamId::West(stream)),
            cycle - delay, zero);
    };
    const auto write = [&](Hemisphere side, U slice, U stream, U cycle) {
        const auto delay = stream_timing::issue_distance(
            layout.vxm_output.column, layout.mem_ports.input_column(slice, StreamDirection::East));
        mem(side, slice, MemInstruction::Write(base, StreamId::East(stream)), cycle + delay, false);
    };
    // Resident repeats are reduction phases. Use independent runs for rows.
    const U cast = start + rows * slot;
    for (U i = 0; i < rows; ++i)
        vxm.runs.push_back({start + i * slot, swiglu(bf16), false});
    for (U i = 0; i < rows; ++i)
        vxm.runs.push_back({cast + i * slot, narrow_bf16(), false});
    const U a = start + arrival, c = cast + arrival;
    const U bytes = bf16 ? 2 : 4;
    for (U rhs = 0; rhs < 2; ++rhs)
        for (U b = 0; b < bytes; ++b) {
            const U stream = 2 * rhs + b % 2;
            read(west, (rhs ? up_result : gate_result).slice + b, 16 + stream, a + 1 + b / 2);
            read(east, east_zero.slice + 4 * rhs + b, stream, a + b / 2, true);
        }
    for (U b = 0; b < 4; ++b) {
        write(east, product.slice + b, 14 + b % 2, a + 1 + swiglu_latency(bf16) + b / 2);
        read(east, product.slice + b, b % 2, c + b / 2);
        read(west, west_zero.slice + b, 16 + b % 2, c + 1 + b / 2, true);
    }
    for (U b = 0; b < 2; ++b)
        write(west, hidden.slice + b, b, c + cast_latency);
    return cast + rows * slot;
}
} // namespace

BinaryProgram build_native_projection(const NativeProjection& spec, bool bind_io)
{
    validate_projection(spec);
    BinaryProgram program;
    MxmProgram mxm;
    mxm.unit = TspSliceSystem::kMxmCountPerHemisphere;
    program.max_cycle = append_projection(program, mxm, spec, 64, 0, (spec.n + tile - 1) / tile);
    program.native_compute_images.push_back({NativeComputeImage::Kind::Mxm, mxm.unit,
                                             encode_mxm_program_image({mxm, 1, false})});
    if (bind_io) {
        bind_input(program, spec);
        bind_weight(program, spec, 1, "weight", "rhs_scale");
        bind_result(program, spec);
    }
    return program;
}

BinaryProgram build_native_ffn(const NativeFfn& spec)
{
    NativeProjection gate{spec.m, spec.k, spec.hidden}, up = gate;
    NativeProjection down{spec.m, spec.hidden, spec.n};
    gate.result = gate_result;
    up.result = up_result;
    gate.bf16_output = up.bf16_output = spec.bf16_projection;
    down.activation = hidden;
    down.bf16_output = spec.bf16_output;
    U i = 0;
    for (auto* p : {&gate, &up, &down}) {
        p->weight = {2 * i, spec.weight_bank, 0};
        p->scale = {8 + 4 * i, 0, 0};
        p->int8_weight = spec.int8_weight[i];
        p->rhs_scale = spec.scale[i];
        p->rhs_transposed = spec.transposed[i];
        ++i;
        validate_projection(*p);
    }
    const U groups = spec.hidden / tile, m = spec.m;
    if (groups * m > 4096 / 2)
        throw std::invalid_argument("native FFN exceeds NVX1 capacity (two commands per hidden vector)");

    BinaryProgram program;
    MxmProgram mxm;
    mxm.unit = TspSliceSystem::kMxmCountPerHemisphere;
    VxmProgram vxm;
    U cycle = 64;
    // Fused consumes each 32-column panel immediately. Tail batches all
    // Gate and Up panels before switching the fabric to SwiGLU.
    const U batch = spec.fused ? 1 : groups;
    for (U first = 0; first < groups; first += batch) {
        cycle = append_projection(program, mxm, gate, cycle, first, batch);
        cycle = append_projection(program, mxm, up, cycle, first, batch);
        cycle = append_swiglu(program, vxm, spec.bf16_projection, cycle, first * m, batch * m);
    }
    program.max_cycle = append_projection(program, mxm, down, cycle, 0, (spec.n + tile - 1) / tile);
    program.native_compute_images.push_back({NativeComputeImage::Kind::Mxm, mxm.unit,
                                             encode_mxm_program_image({mxm, 1, false})});
    program.native_compute_images.push_back({NativeComputeImage::Kind::Vxm, 0,
                                             encode_vxm_program_image(vxm)});
    bind_input(program, gate);
    bind_weight(program, gate, 1, "gate_weight", "gate_scale");
    bind_weight(program, up, 2, "up_weight", "up_scale");
    bind_weight(program, down, 3, "down_weight", "down_scale");
    bind_result(program, down);
    auto handoff = matrix(hidden, m, spec.hidden, groups * m, 2, "swiglu", BindingLayout::Fp16PairPlanar);
    handoff.access = BindingAccess::Internal;
    handoff.index = 3;
    handoff.ready_cycle = cycle;
    program.bindings.push_back(std::move(handoff));
    bind_zero(program, 4, east_zero, Hemisphere::East, "swiglu_gate_zero");
    bind_zero(program, 5, {east_zero.slice + 4, 0, 0}, Hemisphere::East, "swiglu_up_zero");
    bind_zero(program, 6, west_zero, Hemisphere::West, "swiglu_cast_zero");
    return program;
}

} // namespace ftlpu::software::runtime
