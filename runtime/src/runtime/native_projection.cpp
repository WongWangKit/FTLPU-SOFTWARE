#include "ftlpu/software/runtime/native_ffn.hpp"
#include "ftlpu/software/runtime/native_projection.hpp"
#include "ftlpu/software/runtime/stream_timing.hpp"
#include "ftlpu/software/runtime/vxm_top512_program.hpp"
#include "ftlpu/system/tsp_slice_system.hpp"
#include "nmx2_panel.hpp"
#include "native_operator_map.hpp"
#include "native_swiglu.hpp"
#include <algorithm>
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

void validate_projection(const NativeProjection& spec, bool paged = false)
{
    if (spec.m <= 0 || spec.k <= 0 || spec.n <= 0 || (spec.int8_weight && spec.k % tile))
        throw std::invalid_argument("NMX2 requires positive M,K,N and K divisible by " + std::to_string(tile));
    constexpr U depth = hw::kSramDepthRows;
    if (spec.m > depth || spec.k > depth * tile || spec.n > depth * tile ||
        spec.m * ((spec.k + tile - 1) / tile) > depth || spec.m * ((spec.n + tile - 1) / tile) > depth)
        throw std::invalid_argument("NMX2 activation exceeds resident SRAM capacity");
    if (!paged && (spec.m > std::int64_t(rtl::Config{}.accumulator_depth) ||
                   spec.k > depth || spec.n > depth))
        throw std::invalid_argument("NMX2 projection exceeds resident accumulator or SRAM capacity");
    const U m = static_cast<U>(spec.m), k = static_cast<U>(spec.k), n = static_cast<U>(spec.n);
    const U blocks = (k + tile - 1) / tile, groups = (n + tile - 1) / tile;
    const U bytes = spec.bf16_output ? 2 : 4;
    const auto x = spec.activation, w = spec.weight, y = spec.result;
    const U weight_bytes = spec.int8_weight ? 1 : 2;
    if (!std::isfinite(spec.rhs_scale) || spec.rhs_scale <= 0)
        throw std::invalid_argument("NMX2 requires a finite positive rhs_scale");
    if (!spec.int8_weight && spec.rhs_scale != 1.0f)
        throw std::invalid_argument("NMX2 BF16 direct weights require unit rhs_scale");
    check_placement(x, 2, blocks * m);
    const auto physical_rows = groups * blocks * tile;
    check_placement(w, weight_bytes, paged ? std::min(depth, physical_rows) : physical_rows);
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

struct ProjectionWindow {
    U row = 0, rows = 0;
    U weight_begin = 0, weight_end = 0;
    U input_stride = 0, output_stride = 0;
};

U append_projection(OperatorContext ctx, const char *name, BinaryProgram& program, MxmProgram& mxm, const NativeProjection& spec,
                    U load, U first, U groups, ProjectionWindow window = {}, U interval = 32)
{
    using nmx2::distance;
    // Each load shifts a complete panel even for a short BF16 reduction.
    const U stride = static_cast<U>(spec.m), k = (static_cast<U>(spec.k) + tile - 1) / tile * tile;
    const U m = window.rows ? window.rows : stride;
    const U x_stride = window.input_stride ? window.input_stride : stride;
    const U y_stride = window.output_stride ? window.output_stride : stride;
    const U blocks = k / tile, bytes = spec.bf16_output ? 2 : 4;
    const U weight_bytes = spec.int8_weight ? 1 : 2;
    const auto x = spec.activation, w = spec.weight, y = spec.result;
    const U n = static_cast<U>(spec.n);
    const U logical_k = static_cast<U>(spec.k);
    OperatorTile info{stride, n, logical_k, window.row, first * tile, 0, m,
                      std::min(groups * tile, n - first * tile), logical_k, spec.int8_weight ? "INT8" : "BF16"};
    const auto emit = [&](const char *role, U slice, U bank, MemInstruction op, U cycle, U count, U interval) {
        vxm512::emit(program, QueueKind::Mem, InstructionControlUnit::mem_queue(Hemisphere::West, slice, bank),
                     vxm512::mem_cmd(op), {cycle, count, interval, 1, 1, 1, 0, IcuInductionTarget::MemAddress});
        record_access(ctx, name, info.n_begin / tile, program,
                      InstructionControlUnit::mem_queue(Hemisphere::West, slice, bank), role, info);
    };
    // Reuse each weight panel across M rows. Backend address induction keeps
    // each row's FP32 partial sum resident until its final K panel.
    if (spec.int8_weight) {
        // The per-tensor parameter is resident across all N and K panels.
        const U at = load - 4;
        mxm.runs.push_back({MxmStream::Parameter, at, 1, 1,
                            rtl::ParamLoadInstruction{rtl::WeightScaleMode::Fp32}.encode()});
        record_runs(ctx, name, first, mxm, mxm.runs.size() - 1, info);
        for (U b = 0; b < 4; ++b) {
            const auto slice = spec.scale.slice + b;
            emit("scale", slice, spec.scale.bank, MemInstruction::Read(spec.scale.row,
                 StreamId::East(mxm.parameter_streams[b])).with_delay3(),
                 at - distance + slice / hw::kMemSlicesPerGroup, 1, 1);
        }
    }
    for (U g = first; g < first + groups; ++g) {
        // K indices stay global for Store/AccStore/AccOut selection, while
        // only the weight SRAM address is relative to the current page.
        const U begin = window.weight_begin > g * k ? (window.weight_begin - g * k) / tile : 0;
        const U end = window.weight_end ? std::min(blocks, (window.weight_end - g * k) / tile) : blocks;
        for (U block = begin; block < end; ++block) {
            const bool last = block + 1 == blocks;
            using Op = rtl::BackendOperation;
            const auto op = block == 0 ? (last ? Op::DirectOut : Op::Store)
                                       : (last ? Op::AccOut : Op::AccStore);
            info.n_begin = g * tile;
            info.k_begin = block * tile;
            info.columns = std::min(tile, n - info.n_begin);
            info.depth = std::min(tile, logical_k - info.k_begin);
            const auto from = mxm.runs.size();
            const auto panel = nmx2::append_panel(mxm, load, m, interval,
                spec.int8_weight ? rtl::WeightFormat::Int8 : rtl::WeightFormat::Bf16Direct,
                op, last && spec.bf16_output);
            record_runs(ctx, name, g, mxm, from, info);
            for (U b = 0; b < weight_bytes; ++b) {
                const U stream = spec.int8_weight ? mxm.weight_q_stream :
                                 b ? rtl::Config::raw_weight_hi : rtl::Config::raw_weight_lo;
                emit("weight", w.slice + b, w.bank, MemInstruction::Read(w.row + g * k + block * tile - window.weight_begin,
                     StreamId::East(stream)).with_delay3(),
                     load - distance + (w.slice + b) / hw::kMemSlicesPerGroup, tile, 1);
            }
            for (U b = 0; b < 2; ++b) {
                emit("activation", x.slice + b, x.bank, MemInstruction::Read(x.row + block * x_stride + window.row,
                     StreamId::East(8 + b)).with_delay3(),
                     panel.compute - distance + (x.slice + b) / hw::kMemSlicesPerGroup, m, interval);
            }
            if (last) {
                for (U b = 0; b < bytes; ++b)
                    emit("result", y.slice + b, y.bank, MemInstruction::Write(y.row + g * y_stride + window.row, StreamId::West(16 + b)),
                         panel.backend + nmx2::result_latency + distance - (y.slice + b) / hw::kMemSlicesPerGroup, m, interval);
            }
            load = panel.backend + m * interval + tile;
        }
    }
    return load;
}

void bind_weight(BinaryProgram& program, const NativeProjection& spec, U index,
                 const char* name, const char* scale_name, U page_rows = 0)
{
    using Layout = BindingLayout;
    const U k = static_cast<U>(spec.k), n = static_cast<U>(spec.n);
    const U rows = ((n + tile - 1) / tile) * ((k + tile - 1) / tile) * tile;
    const U bytes = spec.int8_weight ? 1 : 2;
    auto weight = spec.rhs_transposed
        ? matrix(spec.weight, n, k, rows, bytes, name,
                 spec.int8_weight ? Layout::Nmx2Int8WeightNK : Layout::Nmx2Bf16WeightNK)
        : matrix(spec.weight, k, n, rows, bytes, name,
                 spec.int8_weight ? Layout::Nmx2Int8WeightKN : Layout::Nmx2Bf16WeightKN);
    weight.index = index;
    if (page_rows) {
        weight.paged_weight = true;
        weight.instruction_count = weight.page_rows = page_rows;
        weight.page_count = (rows + page_rows - 1) / page_rows;
        weight.page_granularity = tile;
        weight.page_role_group_count = weight.page_bank_count = 1;
        weight.page_items_per_slice_group = page_rows / tile;
        weight.page_storage_slices = weight.slices;
        weight.page_banks.assign(weight.page_count, weight.bank);
        weight.page_slice_group_bases.assign(weight.page_count, 0);
        weight.page_slice_group_counts.assign(weight.page_count, 1);
        weight.page_base_rows.assign(weight.page_count, 0);
        for (U base = 0; base < rows; base += page_rows)
            weight.page_row_counts.push_back(std::min(page_rows, rows - base));
    }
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
    program.bindings.push_back(matrix(spec.activation, m, k, ((k + tile - 1) / tile) * m, 2,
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
U append_swiglu(OperatorContext ctx, const NativeProjection &gate, BinaryProgram& program, VxmProgram& vxm, bool bf16,
                U start, U base, U rows)
{
    using namespace nvx1;
    constexpr auto east = Hemisphere::East, west = Hemisphere::West;
    const auto layout = make_configured_stream_layout();
    const U m = static_cast<U>(gate.m), n = static_cast<U>(gate.n);
    const U panel = base / m;
    const OperatorTile info{m, n, 0, base % m, panel * tile, 0, std::min(m, rows),
                            std::min(n - panel * tile, ((base % m + rows + m - 1) / m) * tile), 0,
                            bf16 ? "BF16" : "FP32"};
    const auto mem = [&](Hemisphere side, U slice, MemInstruction op, U cycle, bool zero) {
        const auto q = InstructionControlUnit::mem_queue(side, slice, 0);
        vxm512::emit(program, QueueKind::Mem, q, vxm512::mem_cmd(op),
                     {cycle, rows, slot, zero ? 0 : 1, 1, 1, 0, IcuInductionTarget::MemAddress});
        const char *role = zero ? "zero" : side == east ? "product" :
            slice >= hidden.slice && slice < hidden.slice + 2 ? "result" :
            slice >= up_result.slice && slice < up_result.slice + 4 ? "up" : "gate";
        record_access(ctx, "SwiGLU", panel, program, q, role, info);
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
    const auto from = vxm.runs.size();
    const U cast = start + rows * slot;
    for (U i = 0; i < rows; ++i)
        vxm.runs.push_back({start + i * slot, swiglu(bf16), false});
    for (U i = 0; i < rows; ++i)
        vxm.runs.push_back({cast + i * slot, narrow_bf16(), false});
    record_runs(ctx, panel, vxm, from, info);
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
using nmx2::swiglu_rows;
constexpr U depth = hw::kSramDepthRows;

// The last direct BF16 panel is zero-padded during the weight upload.
// Use this same physical stride for placement, page boundaries and issue.
U panel_rows(const NativeProjection& p)
{
    return static_cast<U>((p.k + tile - 1) / tile * tile);
}

U weight_rows(const NativeProjection& p)
{
    return static_cast<U>((p.n + tile - 1) / tile * panel_rows(p));
}

U page_size(const NativeProjection& p, U swiglu_m = 0)
{
    return nmx2::weight_page_rows(weight_rows(p), static_cast<U>(p.k), swiglu_m);
}

void finish_block(BinaryProgram& parent, BinaryProgram& block, U cycles,
                  const MxmProgram& mxm, const VxmProgram& vxm)
{
    if (!mxm.runs.empty())
        block.native_compute_images.push_back({NativeComputeImage::Kind::Mxm, mxm.unit,
                                                encode_mxm_program_image({mxm, 1, false})});
    if (!vxm.runs.empty())
        block.native_compute_images.push_back({NativeComputeImage::Kind::Vxm, 0,
                                                encode_vxm_program_image(vxm)});
    for (auto& use : block.weight_page_uses) use.release_cycle = cycles;
    block.max_cycle = cycles;
    parent.max_cycle += cycles;
    parent.native_blocks.push_back(std::move(block));
}

// A stripe must visit all its K pages before the next stripe can reuse
// accumulator address zero. Gate and Up may share a launch only at full K.
void projection_blocks(BinaryProgram& parent, const NativeProjection& p, U index, const char *name,
                       U page, U external_m, OperatorMap *map, const NativeProjection* up = nullptr, bool fused = false)
{
    const U total = weight_rows(p);
    const U m = static_cast<U>(p.m), k = panel_rows(p);
    const U stripe = std::min<U>(rtl::Config{}.accumulator_depth,
                                 up ? swiglu_rows / (page / k) : m);
    for (U row = 0; row < m; row += stripe) {
        for (U begin = 0; begin < total; begin += page) {
            const U end = std::min(total, begin + page);
            // The input and final output retain their full M stride. Gate,
            // Up and SwiGLU are packed into the current scratch window.
            const ProjectionWindow window{row, std::min(m - row, stripe), begin, end,
                                          index == 3 ? m : external_m, index == 3 ? external_m : m};
            BinaryProgram block;
            MxmProgram mxm;
            mxm.unit = TspSliceSystem::kMxmCountPerHemisphere;
            VxmProgram vxm;
            block.weight_page_uses.push_back({index, begin / page, static_cast<std::uint16_t>(p.weight.bank)});
            if (up)
                block.weight_page_uses.push_back({index + 1, begin / page, static_cast<std::uint16_t>(up->weight.bank)});
            U cycle = 64;
            const U limit = (end + k - 1) / k;
            for (U g = begin / k; g < limit;) {
                const U batch = up && fused ? 1 : limit - g;
                const OperatorContext ctx{map, "block", parent.native_blocks.size()};
                cycle = append_projection(ctx, name, block, mxm, p, cycle, g, batch, window);
                if (up) {
                    cycle = append_projection(ctx, "Up", block, mxm, *up, cycle, g, batch, window);
                    if (window.rows == m)
                        cycle = append_swiglu(ctx, p, block, vxm, p.bf16_output, cycle, g * m, batch * m);
                    else
                        for (U t = g; t < g + batch; ++t)
                            cycle = append_swiglu(ctx, p, block, vxm, p.bf16_output, cycle, t * m + row, window.rows);
                }
                g += batch;
            }
            finish_block(parent, block, cycle, mxm, vxm);
        }
    }
}

void gate_up_blocks(BinaryProgram& program, const NativeProjection& gate,
                    const NativeProjection& up, U page, U external_m, bool fused, OperatorMap *map)
{
    if (gate.k <= depth) {
        projection_blocks(program, gate, 1, "Gate", page, external_m, map, &up, fused);
        return;
    }
    // A partial K page holds the only live accumulator. Complete each
    // projection separately before consuming the resident gate/up vectors.
    projection_blocks(program, gate, 1, "Gate", page, external_m, map);
    projection_blocks(program, up, 2, "Up", page, external_m, map);
    const U rows = static_cast<U>(gate.m * gate.n / tile);
    for (U base = 0; base < rows; base += swiglu_rows) {
        BinaryProgram block;
        VxmProgram vxm;
        const OperatorContext ctx{map, "block", program.native_blocks.size()};
        const U cycles = append_swiglu(ctx, gate, block, vxm, gate.bf16_output, 64, base,
                                       std::min(swiglu_rows, rows - base));

        finish_block(program, block, cycles, {}, vxm);
    }
}
} // namespace

BinaryProgram build_native_projection(const NativeProjection& spec, bool bind_io, OperatorContext ctx)
{
    // Only a standalone binding owns the weight page and its C2C transfers.
    // A K reduction may span launches, with all M partials staying in the
    // accumulator until the last physical panel emits the result.
    const bool can_page = bind_io && spec.weight.row == 0 &&
                          depth >= tile &&
                          spec.m <= std::int64_t(rtl::Config{}.accumulator_depth);
    validate_projection(spec, can_page);
    BinaryProgram program;
    if (can_page && (weight_rows(spec) > depth || spec.n > depth)) {
        const U k = panel_rows(spec);
        const U groups = weight_rows(spec) / k;
        // Prefer whole output panels. If even one is too large, split
        // on physical K tiles. Never issue a partial tile at a page edge.
        U page = depth / tile * tile;
        if (k <= depth) {
            const U capacity = depth / k;
            const U pages = (groups + capacity - 1) / capacity;
            page = ((groups + pages - 1) / pages) * k;
        }
        projection_blocks(program, spec, 1, "Matmul", page, static_cast<U>(spec.m), ctx.map);
        bind_input(program, spec);
        bind_weight(program, spec, 1, "weight", "rhs_scale", page);
        bind_result(program, spec);
        return program;
    }
    MxmProgram mxm;
    mxm.unit = TspSliceSystem::kMxmCountPerHemisphere;
    // A BF16 direct-output panel has no accumulator feedback or VXM
    // consumer. Its activation and result planes use distinct queues, so
    // consecutive rows can advance on consecutive native MXM launch edges.
    const U interval = bind_io && !spec.int8_weight && spec.k <= tile ? 1u : 32u;
    program.max_cycle = append_projection(ctx, bind_io ? "Matmul" : "Router", program, mxm, spec,
                                          64, 0, (spec.n + tile - 1) / tile, {}, interval);
    program.native_compute_images.push_back({NativeComputeImage::Kind::Mxm, mxm.unit,
                                             encode_mxm_program_image({mxm, 1, false})});

    if (bind_io) {
        bind_input(program, spec);
        bind_weight(program, spec, 1, "weight", "rhs_scale");
        bind_result(program, spec);
    }
    return program;
}

BinaryProgram build_native_ffn(const NativeFfn& spec, OperatorMap *map)
{
    NativeProjection gate{spec.m, spec.k, spec.hidden}, up = gate;
    NativeProjection down{spec.m, spec.hidden, spec.n};
    gate.result = gate_result;
    up.result = up_result;
    gate.bf16_output = up.bf16_output = spec.bf16_projection;
    down.activation = hidden;
    down.bf16_output = spec.bf16_output;
    if (spec.hidden <= 0 || spec.hidden % tile || spec.k % tile)
        throw std::invalid_argument("NMX2 FFN requires tile-aligned input and hidden dimensions");
    if (spec.m <= 0 || spec.m > depth || spec.hidden > depth * tile)
        throw std::invalid_argument("NMX2 activation exceeds resident SRAM capacity");
    const U groups = static_cast<U>(spec.hidden / tile), m = static_cast<U>(spec.m);
    const U scratch_m = std::min(m, depth / groups);
    U i = 0;
    for (auto* p : {&gate, &up, &down}) {
        p->weight = {2 * i, spec.weight_bank, 0};
        p->scale = {8 + 4 * i, 0, 0};
        p->int8_weight = spec.int8_weight[i];
        p->rhs_scale = spec.scale[i];
        p->rhs_transposed = spec.transposed[i];
        ++i;
        auto window = *p;
        window.m = scratch_m;
        validate_projection(window, true);
    }
    check_placement(gate.activation, 2, m * static_cast<U>(spec.k / tile));
    check_placement(down.result, spec.bf16_output ? 2 : 4,
                    m * static_cast<U>((spec.n + tile - 1) / tile));
    const U gate_page = page_size(gate, scratch_m), down_page = page_size(down);
    const bool paged = m > rtl::Config{}.accumulator_depth || groups * m > swiglu_rows ||
                       weight_rows(gate) > depth || weight_rows(down) > depth;
    BinaryProgram program;
    std::size_t handoff_cycle = 0;
    if (paged) {
        for (U first = 0; first < m; first += scratch_m) {
            auto g = gate, u = up, d = down;
            g.m = u.m = d.m = std::min(scratch_m, m - first);
            g.activation.row = u.activation.row = d.result.row = first;
            const auto first_run = map ? map->runs.size() : 0;
            const auto first_binding = map ? map->bindings.size() : 0;
            gate_up_blocks(program, g, u, gate_page, m, spec.fused, map);
            handoff_cycle = program.max_cycle;
            projection_blocks(program, d, 3, "Down", down_page, m, map);
            // Scratch windows reuse row zero. Keep the logical M coordinate
            // global in the sidecar so dependencies cannot cross windows.
            if (map) {
                const auto rebase = [&](auto &records, std::size_t start) {
                    for (; start < records.size(); ++start) {
                        auto &region = records[start].tile;
                        if (!region.m) continue;
                        region.m = m;
                        region.m_begin += first;
                    }
                };
                rebase(map->runs, first_run);
                rebase(map->bindings, first_binding);
            }
        }
    } else {
        MxmProgram mxm;
        mxm.unit = TspSliceSystem::kMxmCountPerHemisphere;
        VxmProgram vxm;
        U cycle = 64;
        // Fused consumes each 32-column panel immediately. Tail batches all
        // Gate and Up panels before switching the fabric to SwiGLU.
        const U batch = spec.fused ? 1 : groups;
        for (U first = 0; first < groups; first += batch) {
            cycle = append_projection({map}, "Gate", program, mxm, gate, cycle, first, batch);
            cycle = append_projection({map}, "Up", program, mxm, up, cycle, first, batch);
            cycle = append_swiglu({map}, gate, program, vxm, spec.bf16_projection, cycle, first * m, batch * m);
        }
        program.max_cycle = append_projection({map}, "Down", program, mxm, down, cycle, 0, (spec.n + tile - 1) / tile);
        program.native_compute_images.push_back({NativeComputeImage::Kind::Mxm, mxm.unit,
                                                 encode_mxm_program_image({mxm, 1, false})});
        program.native_compute_images.push_back({NativeComputeImage::Kind::Vxm, 0,
                                                 encode_vxm_program_image(vxm)});
        handoff_cycle = cycle;
    }
    bind_input(program, gate);
    bind_weight(program, gate, 1, "gate_weight", "gate_scale", paged ? gate_page : 0);
    bind_weight(program, up, 2, "up_weight", "up_scale", paged ? gate_page : 0);
    bind_weight(program, down, 3, "down_weight", "down_scale", paged ? down_page : 0);
    bind_result(program, down);
    auto handoff = matrix(hidden, scratch_m, spec.hidden, groups * scratch_m, 2, "swiglu", BindingLayout::Fp16PairPlanar);
    handoff.access = BindingAccess::Internal;
    handoff.index = 3;
    handoff.ready_cycle = handoff_cycle;
    program.bindings.push_back(std::move(handoff));
    bind_zero(program, 4, east_zero, Hemisphere::East, "swiglu_gate_zero");
    bind_zero(program, 5, {east_zero.slice + 4, 0, 0}, Hemisphere::East, "swiglu_up_zero");
    bind_zero(program, 6, west_zero, Hemisphere::West, "swiglu_cast_zero");
    return program;
}

} // namespace ftlpu::software::runtime
