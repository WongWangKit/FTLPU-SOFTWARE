#include "ftlpu/compiler/Native/native_ffn.hpp"
#include "ftlpu/compiler/Target/attention_program.hpp"
#include "ftlpu/compiler/Native/resident_vector_program.hpp"
#include "ftlpu/sxm/config.hpp"
#include "ftlpu/compiler/Native/native_projection.hpp"
#include "ftlpu/software/runtime/stream_timing.hpp"
#include "ftlpu/software/runtime/nmx2_page.hpp"
#include "ftlpu/software/runtime/vxm_top512_program.hpp"
#include "ftlpu/system/tsp_slice_system.hpp"
#include "ftlpu/compiler/Native/matmul_plan.hpp"
#include "native_operator_map.hpp"
#include "native_swiglu.hpp"
#include "ftlpu/compiler/Native/resident_ffn_schedule.hpp"
#include <algorithm>
#include <cmath>
#include <map>

namespace ftlpu::compiler::native {
using namespace ftlpu::software::runtime;
namespace {
using U = std::uint32_t;
using matmul::tile;
static_assert(hw::kMxmRows == tile && hw::kMxmColumns == tile);

matmul::WeightLayout weights(const NativeProjection& p)
{
    return matmul::WeightLayout({p.m, p.k, p.n, tile});
}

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
    const auto shape = weights(spec).shape;
    if (spec.m > depth || spec.k > depth * tile || spec.n > depth * tile ||
        spec.m * shape.k_tiles() > depth || spec.m * shape.n_tiles() > depth)
        throw std::invalid_argument("NMX2 activation exceeds resident SRAM capacity");
    if (!paged && (spec.m > std::int64_t(rtl::Config{}.accumulator_depth) ||
                   spec.k > depth || spec.n > depth))
        throw std::invalid_argument("NMX2 projection exceeds resident accumulator or SRAM capacity");
    const U m = static_cast<U>(spec.m);
    const U blocks = static_cast<U>(shape.k_tiles()), groups = static_cast<U>(shape.n_tiles());
    const U bytes = spec.bf16_output ? 2 : 4;
    const auto x = spec.activation, w = spec.weight, y = spec.result;
    const U weight_bytes = spec.int8_weight ? 1 : 2;
    if (!std::isfinite(spec.rhs_scale) || spec.rhs_scale <= 0)
        throw std::invalid_argument("NMX2 requires a finite positive rhs_scale");
    if (!spec.int8_weight && spec.rhs_scale != 1.0f)
        throw std::invalid_argument("NMX2 BF16 direct weights require unit rhs_scale");
    check_placement(x, 2, blocks * m);
    const U physical_rows = static_cast<U>(weights(spec).weight_rows());
    if (!spec.page_slices || spec.page_slices > Nmx2Page::max_slices ||
        (spec.page_slices > 1 && (!spec.int8_weight || w.row)))
        throw std::invalid_argument("invalid NMX2 weight slice reservation");
    const U reserved = std::max(weight_bytes, spec.page_slices);
    check_placement(w, reserved, paged ? std::min(depth, physical_rows) : physical_rows);
    check_placement(y, bytes, groups * m);
    // Each plane has its own MEM queue. Sharing one would require merging
    // its read and write runs and proving address lifetimes.
    const auto conflict = [](ProjectionPlacement a, U na, ProjectionPlacement b, U nb) {
        return matmul::Planes{a.slice, a.bank, na}.conflicts({b.slice, b.bank, nb});
    };
    if (spec.int8_weight) {
        check_placement(spec.scale, 4, 1);
        if (conflict(spec.scale, 4, x, 2) || conflict(spec.scale, 4, w, reserved) ||
            conflict(spec.scale, 4, y, bytes))
            throw std::invalid_argument("NMX2 scale aliases a data queue");
    }
    if (spec.alternate_slice) {
        const ProjectionPlacement alt{*spec.alternate_slice, w.bank, 0};
        check_placement(alt, reserved, std::min(depth, physical_rows));
        if (!paged || spec.page_slices < 2 || spec.streams.result + 4 > ResidentMxmPorts::overlap_streams ||
            conflict(alt, reserved, w, reserved) || conflict(alt, reserved, x, 2) ||
            conflict(alt, reserved, y, bytes) || conflict(alt, reserved, spec.scale, 4))
            throw std::invalid_argument("invalid NMX2 prefetch queue or stream reservation");
    }
    if (conflict(x, 2, w, reserved) || conflict(x, 2, y, bytes) || conflict(w, reserved, y, bytes))
        throw std::invalid_argument("NMX2 projection requires distinct MEM queues");
}

struct ProjectionWindow {
    U row = 0, rows = 0;
    U weight_begin = 0, weight_end = 0;
    U input_stride = 0, output_stride = 0;
    U page_index = 0;
};

U append_projection(OperatorContext ctx, const char *name, BinaryProgram& program, MxmProgram& mxm, const NativeProjection& spec,
                    U load, U first, U groups, ProjectionWindow window = {})
{
    using matmul::distance;
    // Each load shifts a complete panel even for a short BF16 reduction.
    constexpr U interval = 1;
    matmul::ResidentTimeline timeline{load};
    timeline.ping_pong = spec.ping_pong;
    timeline.activation_stream = static_cast<uint8_t>(spec.streams.activation);
    if (mxm.runs.empty()) spec.streams.bind(mxm);
    const auto layout = weights(spec);
    const auto& shape = layout.shape;
    const U stride = static_cast<U>(spec.m), k = static_cast<U>(layout.panel_rows());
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
        matmul::append_parameter(mxm, at, rtl::WeightScaleMode::Fp32, false);
        record_runs(ctx, name, first, mxm, mxm.runs.size() - 1, info);
        for (U b = 0; b < 4; ++b) {
            const auto slice = spec.scale.slice + b;
            emit("scale", slice, spec.scale.bank, MemInstruction::Read(spec.scale.row,
                 StreamId::East(mxm.parameter_streams[b])).with_delay3(),
                 at - distance + slice / hw::kMemSlicesPerGroup, 1, 1);
        }
    }
    const matmul::Page span{window.weight_begin,
        window.weight_end ? window.weight_end : layout.weight_rows(), k, tile};
    const auto issue = [&](U g, U block, U accumulator) {
            const auto reduction = matmul::Reduction{true, true}.part(block, blocks);
            info.n_begin = g * tile;
            info.k_begin = block * tile;
            info.columns = static_cast<U>(shape.live_n(g));
            info.depth = static_cast<U>(shape.live_k(block));
            const auto from = mxm.runs.size();
            const auto format = spec.int8_weight ? rtl::WeightFormat::Int8 : rtl::WeightFormat::Bf16Direct;
            auto launch = timeline.next(m, format, reduction, spec.bf16_output, accumulator);
            const auto panel = matmul::append(mxm, launch);
            record_runs(ctx, name, g, mxm, from, info);
            for (U b = 0; b < weight_bytes; ++b) {
                const U stream = spec.int8_weight ? mxm.weight_q_stream :
                                 b ? rtl::Config::raw_weight_hi : rtl::Config::raw_weight_lo;
                U slice = w.slice + b;
                U row = g * k + block * tile - window.weight_begin;
                if (window.weight_end && spec.page_slices > 1) {
                    const Nmx2Page page(window.weight_end - window.weight_begin, spec.page_slices);
                    const auto part = page.slice_for(row);
                    if ((window.page_index & 1) && spec.alternate_slice)
                        slice = *spec.alternate_slice;
                    slice += part;
                    row -= page.begin(part);
                }
                emit("weight", slice, w.bank, MemInstruction::Read(w.row + row,
                     StreamId::East(stream)).with_delay3(),
                     panel.load - distance + slice / hw::kMemSlicesPerGroup, tile, 1);
            }
            for (U b = 0; b < 2; ++b) {
                emit("activation", x.slice + b, x.bank, MemInstruction::Read(x.row + block * x_stride + window.row,
                     StreamId::East(spec.streams.activation + b)).with_delay3(),
                     panel.compute - distance + (x.slice + b) / hw::kMemSlicesPerGroup, m, interval);
            }
            if (reduction.last) {
                for (U b = 0; b < bytes; ++b)
                    emit("result", y.slice + b, y.bank, MemInstruction::Write(y.row + g * y_stride + window.row, StreamId::West(spec.streams.result + b)),
                         panel.backend + matmul::result_latency + distance - (y.slice + b) / hw::kMemSlicesPerGroup, m, interval);
            }
            load = panel.backend + m + matmul::result_latency + distance;
    };
    // Split a logical N tile at page and SwiGLU consumer boundaries. K is
    // always reduced in order. Split-K pages own a single live ACC range.
    for (U base = first; base < first + groups;) {
        const auto range = span.k_tiles(base);
        U count = 1;
        if (spec.n_panels && range.begin == 0 && range.end == blocks) {
            count = std::min(first + groups - base, spec.n_panels - base % spec.n_panels);
            if (span.k_tiles(base + count - 1).end != blocks) --count;
        }
        if (count * m > hw::kMxmAccumulatorRows)
            throw std::invalid_argument("NMX2 projection tile exceeds accumulator capacity");
        const U step = spec.k_panels ? spec.k_panels : blocks;
        for (U start = U(range.begin); start < range.end; start += step)
            for (U offset = 0; offset < count; ++offset)
                for (U block = start; block < std::min(start + step, U(range.end)); ++block)
                    issue(base + offset, block, offset * m);
        base += count;
    }
    return load;
}

// The binding, MEM addresses and MXM reduction must use identical cuts.
// Only the first logical page can have an internal launch boundary.
struct ProjectionPages {
    U rows, capacity, prefix;
    ProjectionPages(const NativeProjection& spec, U page_rows)
        : rows(U(weights(spec).weight_rows())), capacity(page_rows),
          prefix(spec.alternate_slice ? spec.dma_prefix_rows : 0) {
        if (prefix && (prefix >= capacity || prefix % tile || rows <= capacity ||
                       (capacity >= spec.k && prefix % spec.k)))
            throw std::invalid_argument("invalid NMX2 cold page boundary");
    }
    U size() const { return (rows + capacity - 1) / capacity + (prefix != 0); }
    U begin(U i) const {
        if (!i) return 0;
        if (prefix && i == 1) return prefix;
        return std::min(rows, (i - (prefix != 0)) * capacity);
    }
};

void bind_weight(BinaryProgram& program, const NativeProjection& spec, U index,
                 const char* name, const char* scale_name, U page_rows = 0)
{
    using Layout = BindingLayout;
    const U k = static_cast<U>(spec.k), n = static_cast<U>(spec.n);
    const U rows = static_cast<U>(weights(spec).weight_rows());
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
        const ProjectionPages windows(spec, page_rows);
        weight.page_count = windows.size();
        weight.page_granularity = tile;
        weight.page_bank_count = 1;
        weight.page_role_group_count = spec.page_slices;
        weight.page_items_per_slice_group = Nmx2Page(page_rows, spec.page_slices).rows(0) / tile;
        weight.page_storage_slices = weight.slices;
        for (U i = 1; i < spec.page_slices; ++i)
            weight.page_storage_slices.push_back(static_cast<std::uint16_t>(spec.weight.slice + i));
        weight.page_banks.assign(weight.page_count, weight.bank);
        weight.page_slice_group_bases.assign(weight.page_count, 0);
        if (spec.alternate_slice && weight.page_count > 1) {
            for (U i = 0; i < spec.page_slices; ++i)
                weight.page_storage_slices.push_back(static_cast<std::uint16_t>(*spec.alternate_slice + i));
            for (U i = 1; i < weight.page_count; i += 2)
                weight.page_slice_group_bases[i] = static_cast<std::uint16_t>(spec.page_slices);
        }
        weight.page_base_rows.assign(weight.page_count, 0);
        for (U i = 0; i < windows.size(); ++i) {
            const U count = windows.begin(i + 1) - windows.begin(i);
            weight.page_row_counts.push_back(count);
            weight.page_slice_group_counts.push_back(
                static_cast<std::uint16_t>(Nmx2Page(count, spec.page_slices).size()));
        }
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
    program.bindings.push_back(matrix(spec.activation, m, k, static_cast<U>(weights(spec).shape.k_tiles()) * m, 2,
                                      "activation", BindingLayout::Fp16PairPlanar));
}

void bind_result(BinaryProgram& program, const NativeProjection& spec)
{
    const U m = static_cast<U>(spec.m), n = static_cast<U>(spec.n);
    auto result = matrix(spec.result, m, n, static_cast<U>(weights(spec).shape.n_tiles()) * m,
        spec.bf16_output ? 2 : 4, "result",
        spec.bf16_output ? BindingLayout::Fp16PairPlanar : BindingLayout::Fp32QuadPlanar);
    result.access = BindingAccess::Output;
    result.ready_cycle = program.max_cycle;
    program.bindings.push_back(std::move(result));
}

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
                U start, U base, U rows, const SwiGLUPorts& ports, SwiGLURelease* release = nullptr)
{
    const auto& [gate_result, up_result, hidden, product, west_zero, east_zero] = ports;
    using namespace nvx1;
    constexpr auto east = Hemisphere::East, west = Hemisphere::West;
    const auto layout = make_configured_stream_layout();
    const U m = static_cast<U>(gate.m), n = static_cast<U>(gate.n);
    const U panel = base / m;
    const OperatorTile info{m, n, 0, base % m, panel * tile, 0, std::min(m, rows),
                            std::min(n - panel * tile, ((base % m + rows + m - 1) / m) * tile), 0,
                            bf16 ? "BF16" : "FP32"};
    // An output_each command has a 10-bit repeat count. Each chunk owns its
    // full MEM queue domains; no later write can interrupt an earlier read.
    constexpr U maxCount = matmul::vector_repeat;
    if (rows > maxCount) {
        for (U i=0;i<rows;i+=maxCount)
            start=append_swiglu(ctx,gate,program,vxm,bf16,start,base+i,std::min(maxCount,rows-i),ports,release);
        return start;
    }
    const SwiGLUFrame frame(rows,bf16);
    const auto& activation = frame.activation;
    const auto& narrow = frame.cast;
    constexpr U input = SwiGLUFrame::input;
    U end = start;
    U period = U(activation.ii);
    const auto mem = [&](Hemisphere side, U slice, MemInstruction op, U cycle, bool zero) {
        end=std::max(end,cycle+(rows-1)*period+1);
        const auto q = InstructionControlUnit::mem_queue(side, slice, 0);
        vxm512::emit(program, QueueKind::Mem, q, vxm512::mem_cmd(op),
                     {cycle, rows, period, zero ? 0 : 1, 1, 1, 0, IcuInductionTarget::MemAddress});
        const char *role = zero ? "zero" : side == east ? "product" :
            slice >= hidden.slice && slice < hidden.slice + 2 ? "result" :
            slice >= up_result.slice && slice < up_result.slice + 4 ? "up" : "gate";
        record_access(ctx, "SwiGLU", panel, program, q, role, info);
    };
    const auto read = [&](Hemisphere side, U slice, U stream, U cycle, bool zero = false) {
        const auto delay = ftlpu::software::stream_timing::issue_distance(
            layout.mem_ports.output_column(slice, StreamDirection::West), layout.vxm_input.column);
        mem(side, slice, MemInstruction::Read(zero ? 0 : base, StreamId::West(stream)),
            cycle - delay, zero);
    };
    const auto write = [&](Hemisphere side, U slice, U stream, U cycle) {
        const auto delay = ftlpu::software::stream_timing::issue_distance(
            layout.vxm_output.column, layout.mem_ports.input_column(slice, StreamDirection::East));
        mem(side, slice, MemInstruction::Write(base, StreamId::East(stream)), cycle + delay, false);
    };
    auto issue = [&](VxmCommand command,U cycle) {
        const auto from=vxm.runs.size();
        vxm.runs.push_back({cycle,outputs(command, rows),false});
        record_runs(ctx,panel,vxm,from,info);
    };
    issue(swiglu(bf16),start);
    const U a=start+input;
    const U bytes = bf16 ? 2 : 4;
    for (U rhs = 0; rhs < 2; ++rhs)
        for (U b = 0; b < bytes; ++b) {
            const U stream = 2 * rhs + b % 2;
            read(west, (rhs ? up_result : gate_result).slice + b, 16 + stream, a + 1 + b / 2);
            read(east, east_zero.slice + 4 * rhs + b, stream, a + b / 2, true);
        }
    // A MEM ICU can only change direction after its entire repeat finishes.
    if (release) release->input_queues = end;
    for (U b=0;b<4;++b)
        write(east,product.slice+b,14+b%2,a+1+U(activation.latency)+b/2);

    const U cast=std::max(end,start+U(activation.frame));
    // The west mirror of the activation also produces on E6/E7, the
    // fixed BF16 weight streams. Wait for the final beat to clear the
    // shared SR path. The cast uses E0/E1 and may overlap the next load.
    if (release) release->raw_weight_port = cast + hw::kSystemStreamRegisterColumns;
    issue(narrow_bf16(),cast);
    period=U(narrow.ii);
    const U c=cast+input;
    for (U b=0;b<4;++b) {
        read(east,product.slice+b,b%2,c+b/2);
        read(west,west_zero.slice+b,16+b%2,c+1+b/2,true);
    }
    for (U b=0;b<2;++b)
        write(west,hidden.slice+b,b,c+U(narrow.latency));
    return std::max(end,cast+U(narrow.frame));
}
constexpr U swiglu_rows = matmul::swiglu_capacity(matmul::vector_repeat);
constexpr U depth = hw::kSramDepthRows;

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

// Gate and Up share their input port. A subsequent panel can load and
// compute while VXM narrows the previous product. The result planes are
// reused only after the last read of the previous non-preemptible MEM run.
U emit_gate_up(OperatorContext ctx, BinaryProgram& program, MxmProgram& mxm, VxmProgram& vxm,
               const FfnTask& task, U start, U first, U limit, ProjectionWindow window)
{
    const auto& gate=task.gate.spec;
    const auto& up=task.up.spec;
    const U m=U(gate.m), rows=window.rows?window.rows:m;
    const U lastPlane = gate.result.slice + (gate.bf16_output ? 1 : 3);
    const U firstWrite = ResidentGateUp::first_write(U(gate.k), gate.int8_weight,
        matmul::distance - lastPlane / hw::kMemSlicesPerGroup);
    U projection = start, vector = start;
    SwiGLURelease release;
    if (!task.panel_batch)
        throw std::invalid_argument("missing Gate/Up panel batch");
    for (U g = first; g < limit; g += task.panel_batch) {
        const U batch = std::min(limit - g, task.panel_batch);
        projection = task.overlap_swiglu
            ? U(release.next_projection(projection, firstWrite, !gate.int8_weight || !up.int8_weight))
            : vector;
        projection=append_projection(ctx,"Gate",program,mxm,gate,projection,g,batch,window);
        projection=append_projection(ctx,"Up",program,mxm,up,projection,g,batch,window);
        vector=std::max(vector,projection);
        if (rows==m)
            vector=append_swiglu(ctx,gate,program,vxm,gate.bf16_output,vector,g*m,batch*m,task.ports,&release);
        else
            for (U t=g;t<g+batch;++t)
                vector=append_swiglu(ctx,gate,program,vxm,gate.bf16_output,vector,t*m+window.row,rows,task.ports,&release);
    }
    return vector;
}

// A stripe must visit all its K pages before the next stripe can reuse
// accumulator address zero. Gate and Up may share a launch only at full K.
void projection_blocks(BinaryProgram& parent, const NativeProjection& p, U index, const char *name,
                       const matmul::PhysicalPlan& plan, U unit, U external_m, OperatorMap *map,
                       const FfnTask* ffn = nullptr)
{
    const U m = static_cast<U>(p.m);
    const auto* up = ffn ? &ffn->up.spec : nullptr;
    // A tail scratch window can have fewer tokens than the original plan.
    const U stripe = static_cast<U>(plan.row_capacity);
    const ProjectionPages windows(p, U(plan.page_rows));
    if (up && ProjectionPages(*up, U(plan.page_rows)).prefix != windows.prefix)
        throw std::invalid_argument("paired weight windows disagree");
    for (U row = 0; row < m; row += stripe) {
        for (U page = 0; page < windows.size(); ++page) {
            const U begin = windows.begin(page), end = windows.begin(page + 1);
            const matmul::Page span{begin,end,plan.layout.panel_rows(),tile};
            // The input and final output retain their full M stride. Gate,
            // Up and SwiGLU are packed into the current scratch window.
            const ProjectionWindow window{row, std::min(m - row, stripe), begin, end,
                                          index == 3 ? m : external_m, index == 3 ? external_m : m, page};
            BinaryProgram block;
            MxmProgram mxm;
            mxm.unit = unit;
            VxmProgram vxm;
            block.weight_page_uses.push_back({index, page, static_cast<std::uint16_t>(p.weight.bank)});
            if (up)
                block.weight_page_uses.push_back({index + 1, page, static_cast<std::uint16_t>(up->weight.bank)});
            const U first=U(span.first_panel()), limit=U(span.panel_end());
            const OperatorContext ctx{map,"block",parent.native_blocks.size()};
            const U cycle = ffn
                ? emit_gate_up(ctx,block,mxm,vxm,*ffn,64,first,limit,window)
                : append_projection(ctx,name,block,mxm,p,64,first,limit-first,window);
            compress_mxm(ctx, mxm);
            finish_block(parent, block, cycle, mxm, vxm);
        }
    }
}

void gate_up_blocks(BinaryProgram& program, const FfnTask& task, U external_m, OperatorMap *map)
{
    const auto& gate = task.gate.spec;
    const auto& up = task.up.spec;
    const auto& plan = task.gate.plan;
    if (!plan.split_k) {
        projection_blocks(program, gate, 1, "Gate", plan, task.gate.unit, external_m, map, &task);
        return;
    }
    // A partial K page holds the only live accumulator. Complete each
    // projection separately before consuming the resident gate/up vectors.
    projection_blocks(program, gate, 1, "Gate", plan, task.gate.unit, external_m, map);
    projection_blocks(program, up, 2, "Up", task.up.plan, task.up.unit, external_m, map);
    const U rows = static_cast<U>(gate.m * gate.n / tile);
    for (U base = 0; base < rows; base += swiglu_rows) {
        BinaryProgram block;
        VxmProgram vxm;
        const OperatorContext ctx{map, "block", program.native_blocks.size()};
        const U cycles = append_swiglu(ctx, gate, block, vxm, gate.bf16_output, 64, base,
                                       std::min(swiglu_rows, rows - base), task.ports);

        finish_block(program, block, cycles, {}, vxm);
    }
}
} // namespace

static BinaryProgram emit_single(const NativeProjection& spec, const matmul::PhysicalPlan* selected, U unit, OperatorContext ctx)
{
    // Only a standalone binding owns the weight page and its C2C transfers.
    // A K reduction may span launches, with all M partials staying in the
    // accumulator until the last physical panel emits the result.
    const bool bind_io = selected != nullptr;
    const bool can_page = bind_io && spec.weight.row == 0 && depth >= tile;
    validate_projection(spec, can_page);
    BinaryProgram program;
    if (can_page && (selected->page_count() > 1 || spec.n > depth)) {
        const auto& plan = *selected;
        const U page = static_cast<U>(plan.page_rows);
        projection_blocks(program, spec, 1, "Matmul", plan, unit, static_cast<U>(spec.m), ctx.map);
        bind_input(program, spec);
        bind_weight(program, spec, 1, "weight", "rhs_scale", page);
        bind_result(program, spec);
        return program;
    }
    MxmProgram mxm;
    mxm.unit = unit;
    // Reuse an already resident weight page for all M stripes. An ACC
    // boundary alone needs neither an extra C2C load nor a device call.
    const U m = static_cast<U>(spec.m);
    const U stripe = selected ? static_cast<U>(selected->row_capacity) : m;
    if (!stripe || stripe > hw::kMxmAccumulatorRows)
        throw std::invalid_argument("invalid resident MatMul stripe");
    const auto groups = static_cast<U>(weights(spec).shape.n_tiles());
    U cycle = 64;
    for (U row = 0; row < m; row += stripe) {
        const ProjectionWindow window{row, std::min(m - row, stripe)};
        cycle = append_projection(ctx, bind_io ? "Matmul" : "Router", program, mxm,
                                  spec, cycle, 0, groups, window);
    }
    program.max_cycle = cycle;
    compress_mxm(ctx, mxm);
    program.native_compute_images.push_back({NativeComputeImage::Kind::Mxm, mxm.unit,
                                             encode_mxm_program_image({mxm, 1, false})});

    if (bind_io) {
        bind_input(program, spec);
        bind_weight(program, spec, 1, "weight", "rhs_scale");
        bind_result(program, spec);
    }
    return program;
}

BinaryProgram build_embedded_projection(const NativeProjection& spec, OperatorContext ctx)
{
    return emit_single(spec, nullptr, static_cast<U>(matmul::resident_units.unit(1)), ctx);
}

BinaryProgram emit_projection(const ProjectionTask& task, OperatorContext ctx)
{
    return emit_single(task.spec, &task.plan, task.unit, ctx);
}

BinaryProgram emit_ffn(const FfnTask& task, OperatorMap *map)
{
    const auto& gate = task.gate.spec;
    const auto& up = task.up.spec;
    const auto& down = task.down.spec;
    const auto& [gate_result, up_result, hidden, product, west_zero, east_zero] = task.ports;
    const auto& gate_plan = task.gate.plan;
    const auto& down_plan = task.down.plan;
    const U groups = static_cast<U>(gate.n / tile), m = static_cast<U>(gate.m);
    const U scratch_m = task.scratch_rows;
    for (auto p : {gate, up, down}) {
        p.m = scratch_m;
        validate_projection(p, true);
    }
    check_placement(gate.activation, 2, m * static_cast<U>(gate.k / tile));
    check_placement(down.result, down.bf16_output ? 2 : 4,
                    m * static_cast<U>(weights(down).shape.n_tiles()));
    const bool paged = m > gate_plan.row_capacity || m > down_plan.row_capacity || gate_plan.page_count() > 1 ||
                       down_plan.page_count() > 1;
    BinaryProgram program;
    std::size_t handoff_cycle = 0;
    if (paged) {
        for (U first = 0; first < m; first += scratch_m) {
            auto stripe = task;
            auto& g = stripe.gate.spec;
            auto& u = stripe.up.spec;
            auto& d = stripe.down.spec;
            g.m = u.m = d.m = std::min(scratch_m, m - first);
            g.activation.row += first;
            u.activation.row += first;
            d.result.row += first;
            const auto first_run = map ? map->runs.size() : 0;
            const auto first_binding = map ? map->bindings.size() : 0;
            gate_up_blocks(program, stripe, m, map);
            handoff_cycle = program.max_cycle;
            projection_blocks(program, d, 3, "Down", down_plan, task.down.unit, m, map);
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
        mxm.unit = task.gate.unit;
        VxmProgram vxm;
        const U cycle=emit_gate_up({map},program,mxm,vxm,task,64,0,groups,{});
        program.max_cycle = append_projection({map}, "Down", program, mxm, down, cycle, 0, static_cast<U>(weights(down).shape.n_tiles()));
        compress_mxm({map}, mxm);
        program.native_compute_images.push_back({NativeComputeImage::Kind::Mxm, mxm.unit,
                                                 encode_mxm_program_image({mxm, 1, false})});
        program.native_compute_images.push_back({NativeComputeImage::Kind::Vxm, 0,
                                                 encode_vxm_program_image(vxm)});
        handoff_cycle = cycle;
    }
    bind_input(program, gate);
    bind_weight(program, gate, 1, "gate_weight", "gate_scale", paged ? static_cast<U>(gate_plan.page_rows) : 0);
    bind_weight(program, up, 2, "up_weight", "up_scale", paged ? static_cast<U>(gate_plan.page_rows) : 0);
    bind_weight(program, down, 3, "down_weight", "down_scale", paged ? static_cast<U>(down_plan.page_rows) : 0);
    bind_result(program, down);
    auto handoff = matrix(hidden, scratch_m, gate.n, groups * scratch_m, 2, "swiglu", BindingLayout::Fp16PairPlanar);
    handoff.access = BindingAccess::Internal;
    handoff.index = 3;
    handoff.ready_cycle = handoff_cycle;
    program.bindings.push_back(std::move(handoff));
    bind_zero(program, 4, east_zero, Hemisphere::East, "swiglu_gate_zero");
    bind_zero(program, 5, {east_zero.slice + 4, 0, 0}, Hemisphere::East, "swiglu_up_zero");
    bind_zero(program, 6, west_zero, Hemisphere::West, "swiglu_cast_zero");
    return program;
}

#include "native_attention.inc"
} // namespace ftlpu::compiler::native
