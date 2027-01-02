#pragma once

#include "ftlpu/software/runtime/issue_inspector.hpp"
#include "ftlpu/core/instruction_codec.hpp"
#include "ftlpu/sxm/config.hpp"
#include "ftlpu/software/runtime/native_issue_window.hpp"
#include "ftlpu/software/runtime/c2c_packet_routes.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ftlpu::software::runtime {

// Offline proof over the final computation image. Expansion here is static
// analysis only: the executable retains its real finite Macro frontend, and
// DMA/RX/MEM synchronization is never removed from the executable image.
// A lease reserves a whole MEM issue port and a whole ordinary SR route in
// [E,C), including all tiles and passive bridges. At C computation is drained
// or, for explicit one-edge HOLD programs, frozen with the lease still valid;
// a late transport keeps its lease in HOLD until its last SRAM commit and
// transport tail have drained. No assumed DDR latency enters this proof.
class CommonOverlapCalendar {
public:
    enum class ResultPorts { Timed, Pinned };
    struct Selection {
        std::uint32_t launch{};
        std::vector<std::uint16_t> streams{};
    };
    explicit CommonOverlapCalendar(const BinaryProgram& program,
                                   std::size_t max_issues = 8'000'000)
        : streams_(program.hardware.streams_per_direction),
          lanes_(program.hardware.c2c_streams_per_direction),
          tile_rows_(program.hardware.tile_rows),
          stream_issues_(streams_), stream_spans_(streams_)
    {
        const auto& h = program.hardware;
        guard_ = drain_guard(h);
        frozen_ = frozen_page_program(program);
        if (frozen_ && (!tile_rows_ || !program.transport_overlap_protocol))
            throw std::invalid_argument("frozen page requires an explicit MEM/SR lease");
        if (!streams_ || streams_ != hw::kWestStreams || !lanes_ || lanes_ > streams_)
            throw std::invalid_argument("unsupported overlap SR geometry");
        // An MXM-only producer can also attach a final page fence after
        // every native run and its drain guard. NVX1 backpressure prevents
        // inferring a final tick from repeat intervals alone.
        native_begin_ = first_native_issue(program);
        bool held_fifo = false;
        if (!program.native_compute_images.empty() && program.max_cycle) {
            const bool mxm_only = std::ranges::all_of(program.native_compute_images,
                [](const auto& image) { return image.kind == NativeComputeImage::Kind::Mxm; });
            std::uint64_t last = 0;
            bool timed = true;
            visit_native_issue_windows(program, [&](std::string_view kind, auto, auto, auto end) {
                last = std::max(last, end);
                if (kind == "NVX1") timed = false;
            });
            if (mxm_only && program.max_cycle - 1 > last + guard_)
                terminal_stop_ = program.max_cycle - 1;
            if (frozen_) {
                mixed_floors_ = mixed_page_floors(program);
                if (mixed_floors_.empty())
                    throw std::invalid_argument("invalid frozen page rendezvous");
                if (!program.barriers.empty()) validate_mixed_bindings(program);
            } else if (auto stops = drained_mxm_page_stops(program)) mxm_stops_ = std::move(*stops);
            else if (!native_prefix_covers_pages(program)) {
                mixed_floors_ = mixed_page_floors(program);
                if (!program.barriers.empty()) validate_mixed_bindings(program);
            }
            if (terminal_stop_ || !mxm_stops_.empty() || !mixed_floors_.empty()) {
                // Reserve each port for the entire native phase unless the HOLD
                // proof below gives the exact result train. Keep directionless
                // weight IDs separate from westbound activations and results.
                std::set<std::size_t> weights;
                const auto reserve = [&](std::size_t base, std::size_t width, bool weight = false) {
                    if (base >= streams_ || width > streams_ - base)
                        throw std::invalid_argument("invalid native MXM stream range");
                    for (std::size_t i = 0; i < width; ++i) {
                        if (mixed_floors_.empty()) stream_issues_[base+i].add(native_begin_, last);
                        else (weight ? weights : mixed_native_streams_).insert(base+i);
                    }
                };
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
                // A HOLD with transposes needs an independent proof over
                // both byte planes and the full return route. Keep the
                // existing reservations for other HOLD and legacy images.
#ifdef FTLPU_EXPERIMENTAL_PAGE_HOLD
                held_fifo = frozen_ && timed && prove_held_fifos(program, max_issues);
#endif
                const bool canTimeColumns = timed && (!frozen_ || held_fifo) && !mixed_floors_.empty();
                const bool forwardResults = held_fifo && canTimeColumns &&
                    separate_column_results(hw::config::kStreamTopology);
                std::vector<IssueCycles> timedUses(streams_);
#endif
                for (const auto& image : program.native_compute_images) {
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
                    if (image.kind == NativeComputeImage::Kind::Vxm && !mixed_floors_.empty()) {
                        const auto decoded = decode_vxm_program_image(image.words);
                        for (const auto& run : decoded.first.runs) {
                            // Only uses before the final stop need C2C reservations.
                            if (!run.command.columns || run.start > mixed_floors_.rbegin()->first)
                                continue;
                            // A full-width FP32 frame uses every return lane.
                            // On a HOLD timeline its decoded final result is a
                            // fixed edge, so lease all lanes through that edge
                            // plus the ordinary propagation guard. Other frames
                            // and all MXM ports retain the whole-program lease.
                            if (frozen_ && !held_fifo) {
                                std::set<unsigned> fp32;
                                for (const auto& c : run.command.columns->columns) {
                                    if (!c.active) continue;
                                    for (const auto* arg : {&c.lhs, &c.rhs}) {
                                        if (arg->source != VxmColumnSource::Stream ||
                                            arg->format != rtl::Format::Fp32) continue;
                                        for (unsigned b = 0; b < 2 * vxm_column_pairs(arg->format); ++b)
                                            fp32.insert(2 * arg->index + b);
                                    }
                                }
                                if (fp32.size() == streams_ && *fp32.rbegin() < streams_) {
                                    const auto& resident = run.command.resident;
                                    const auto count = resident.count * (run.per_token ? decoded.second : 1u);
                                    const auto last = std::uint64_t(run.start) +
                                        vxm_column_last_result(*run.command.columns, count, resident.interval);
                                    for (auto& issues : stream_issues_) issues.add(run.start, last);
                                    continue;
                                }
                            }
                            const auto& resident = run.command.resident;
                            const auto lastResult = canTimeColumns ? std::uint64_t(run.start) +
                                vxm_column_last_result(*run.command.columns,
                                    resident.count * (run.per_token ? decoded.second : 1u),
                                    resident.interval) : 0;
                            const auto column = [&](std::size_t base, std::size_t width, bool result = false) {
                                if (!canTimeColumns) return reserve(base, width);
                                if (base >= streams_ || width > streams_ - base)
                                    throw std::invalid_argument("invalid native VXM stream range");
                                if (result && forwardResults) return;
                                for (auto s = base; s < base + width; ++s)
                                    timedUses[s].add(run.start, lastResult);
                            };
                            for (const auto& c : run.command.columns->columns) {
                                if (!c.active) continue;
                                for (const auto* arg : {&c.lhs, &c.rhs})
                                    if (arg->source == VxmColumnSource::Stream)
                                        column(2 * arg->index, 2 * vxm_column_pairs(arg->format));
                                if (c.emit) column(2 * c.output_pair, 2 * vxm_column_pairs(c.output), true);
                            }
                        }
                    }
#endif
                    if (image.kind != NativeComputeImage::Kind::Mxm) continue;
                    const auto mxm = decode_mxm_program_image(image.words);
                    const auto& p = mxm.program;
                    reserve(p.weight_q_stream, 1, true);
                    reserve(rtl::Config::raw_weight_lo, 1, true);
                    reserve(rtl::Config::raw_weight_hi, 1, true);
                    for (auto stream : p.parameter_streams) reserve(stream, 1, true);
                    if (p.result_stream >= streams_) {
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
                        if (held_fifo && canTimeColumns && separate_weight_routes(hw::config::kStreamTopology))
                            reserve_result_trains(mxm, timedUses);
                        else
#endif
                            reserve(p.result_stream - streams_, 4);
                    }
                    for (const auto& run : p.runs) if (run.stream == MxmStream::Compute) {
                        const auto stream = rtl::ComputeInstruction::decode(run.word).activation_stream;
                        if (stream >= streams_) reserve(stream - streams_, 2);
                    }
                }
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
                // Keep established routes if a dedicated SR exists. If their
                // union exhausts the fabric, reclaim column streams only
                // after the whole frame, all repetitions and the drain guard.
                if (canTimeColumns) {
                    timed_leases_ = true;
                    for (std::size_t s = 0; s < streams_; ++s)
                        if (!held_fifo && !mixed_native_streams_.contains(s) && !weights.contains(s) &&
                            timedUses[s].runs.empty())
                            timed_leases_ = false;
                    for (std::size_t s = 0; s < streams_; ++s) {
                        if (timedUses[s].runs.empty()) continue;
                        if (timed_leases_) stream_issues_[s] = std::move(timedUses[s]);
                        else mixed_native_streams_.insert(s);
                    }
                }
#endif
                const bool split = separate_weight_routes(hw::config::kStreamTopology);
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
                // A weight ID names a forward port. On an ordinary mixed
                // timeline, keep the established westbound routes first.
                // Only consider extra IDs when no column, activation or
                // result ever reserved the reverse direction. HOLD, NVX1
                // and the existing timed fallback retain their own rules.
                if (split && canTimeColumns && !timed_leases_ && !frozen_ &&
                    program.transport_overlap_protocol)
                    for (auto id : weights)
                        if (!mixed_native_streams_.contains(id))
                            forward_only_.insert(static_cast<std::uint16_t>(id));
#endif
                if (!timed_leases_ || !split)
                    mixed_native_streams_.insert(weights.begin(), weights.end());
            }
        }
        auto computation = program;
        std::set<std::pair<QueueKind,std::size_t>> queue_ids;
        std::erase_if(computation.queues, [&](const auto& q) {
            if (q.kind == QueueKind::C2cDma || q.kind == QueueKind::C2cRx
                || q.kind == QueueKind::C2cTx) return true;
            if (!queue_ids.emplace(q.kind,q.index).second)
                throw std::runtime_error("binary contains a duplicate computation ICU queue");
            if (q.kind == QueueKind::MxmLoad || q.kind == QueueKind::MxmCompute ||
                q.kind == QueueKind::MxmDequant)
                throw std::invalid_argument("expected NMX2 image instead of legacy MXM queue");
            if (q.kind != QueueKind::Mem) return false;
            const auto runs = inspect_mem_macro_runs(program, q, max_issues);
            if (!runs) return false;
            for (const auto& run : *runs) {
                all_issues_.add(run.first, run.last, run.stride);
                mem_issues_[q.index].add(run.first, run.last, run.stride);
                if ((frozen_ || timed_leases_) && run.delay3)
                    long_mem_issues_[q.index].add(run.first, run.last, run.stride);
                if (run.stream >= 2 * streams_)
                    throw std::invalid_argument("overlap proof packed SR is invalid");
                if (run.stream >= streams_)
                    stream_issues_[run.stream - streams_].add(run.first, run.last, run.stride);
                // Address selection stays within this MEM queue. Reserve the
                // map SR as well as the data route for the whole issue train.
                if (run.map_stream) {
                    if (*run.map_stream >= 2 * streams_)
                        throw std::invalid_argument("overlap proof Gather map SR is invalid");
                    stream_issues_[*run.map_stream % streams_].add(run.first,run.last,run.stride);
                }
            }
            return true;
        });
        const auto timeline = inspect_logical_issues(computation,max_issues);
        for (const auto& q : timeline.queues) for (const auto& issue : q.issues) {
            if (issue.cycle > std::numeric_limits<std::uint32_t>::max())
                throw std::invalid_argument("overlap proof exceeds finite cycle bound");
            all_issues_.push_back(issue.cycle);
            const auto& c = issue.instruction;
            const auto bits = static_cast<std::uint64_t>(c.words[0])
                | (static_cast<std::uint64_t>(c.words[1]) << 32);
            const auto mark = [&](std::size_t base, std::size_t width) {
                if (base >= streams_ || width > streams_ - base)
                    throw std::invalid_argument("overlap proof SR range is invalid");
                for (std::size_t i=0; i<width; ++i)
                    stream_issues_[base+i].push_back(issue.cycle);
            };
            const auto packed = [&](std::size_t stream) {
                if (stream >= 2 * streams_)
                    throw std::invalid_argument("overlap proof packed SR is invalid");
                if (stream >= streams_) mark(stream-streams_,1);
            };
            switch (c.instruction_kind) {
            case InstructionKind::Mem: {
                const auto m = isa::decode_mem_instruction(bits);
                if (m.opcode != MemOpcode::Read && m.opcode != MemOpcode::Write &&
                    m.opcode != MemOpcode::Gather)
                    throw std::invalid_argument("unsupported MEM opcode in overlap proof");
                if (m.opcode == MemOpcode::Gather) {
                    if (m.map_stream >= 2 * streams_)
                        throw std::invalid_argument("overlap proof Gather map SR is invalid");
                    mark(m.map_stream % streams_,1);
                }
                mem_issues_[q.index].push_back(issue.cycle);
                if ((frozen_ || timed_leases_) && m.delay3)
                    long_mem_issues_[q.index].push_back(issue.cycle);
                packed(m.stream);
                break;
            }
            case InstructionKind::Vxm:
                (void)decode_vxm_topk_command(c);
                throw std::invalid_argument("cannot prove transport overlap across a TOPK reduction");
            case InstructionKind::Sxm: {
                if (frozen_ && !held_fifo && issue.cycle < mixed_floors_.rbegin()->first)
                    throw std::invalid_argument("unproved SXM tail before a frozen page");
                const auto op = decode_sxm_command(c);
                // The output of a FIFO transpose can appear hundreds of
                // cycles after issue. Include the final superlane, not just
                // the control edge, when recycling a native SR.
                const bool fifo = timed_leases_ && op.opcode == SxmOpcode::FifoTranspose;
                const auto end = issue.cycle + sxm_fifo::execution_cycles - 1;
                if (fifo) all_issues_.add(issue.cycle, end);
                const auto sxm = [&](std::size_t id) {
                    packed(id);
                    if (id < streams_ || !timed_leases_) return;
                    if (fifo) stream_issues_[id-streams_].add(issue.cycle, end);
                    else mixed_native_streams_.insert(id-streams_);
                };
                for (auto id : op.src_streams) sxm(id.stream);
                for (auto id : op.dst_streams) sxm(id.stream);
                break;
            }
            default: throw std::invalid_argument("unproved computation resource in overlap image");
            }
        }
        all_issues_.normalize();
        for (auto& v:stream_issues_) v.normalize();
        // A single reverse MEM, gather-map or SXM issue anywhere in the
        // image excludes the ID. No inference from a gap between issues.
        std::erase_if(forward_only_, [&](auto id) {
            return !c2cCanUseDataStream(id, lanes_) ||
                   !stream_issues_[id].runs.empty() || !stream_spans_[id].empty();
        });
        for (auto& [q,v]:mem_issues_) v.normalize();
        for (auto& [q,v]:long_mem_issues_) v.normalize();
    }

    // The linker and loader must see the same actual cuts, including
    // repeated bindings and all coalesced consumers at a shared stop.
    void validate_mixed_bindings(const BinaryProgram& program) const
    {
        if (mixed_floors_.empty()) return;
        const auto invalid = [] {
            throw std::invalid_argument("mixed page lease requires exact barrier and use association");
        };
        if (program.barriers.size() != mixed_floors_.size() ||
            program.barrier_events.size() != program.barriers.size()) invalid();
        std::set<std::uint32_t> covered;
        auto expected = mixed_floors_.begin();
        for (const auto& barrier : program.barriers) {
            if (expected->first != barrier.stop_cycle) invalid();
            const auto event = std::ranges::find_if(program.barrier_events,
                [&](const auto& e) { return e.event_id == barrier.event_id; });
            if (event == program.barrier_events.end() || event->page_use_indices.empty()) invalid();
            for (const auto index : event->page_use_indices) {
                if (index >= program.weight_page_uses.size() || !covered.insert(index).second) invalid();
                const auto& use = program.weight_page_uses[index];
                const auto* window = common_page_window(program, use);
                if (!window || window->end_cycle != barrier.stop_cycle ||
                    use.transport_launch_cycle < expected->second ||
                    use.transport_launch_cycle > barrier.stop_cycle) invalid();
            }
            ++expected;
        }
        if (covered.size() != program.weight_page_uses.size()) invalid();
    }

    static std::uint64_t drain_guard(const ExecutableHardwareConfig& h) {
        return common_compute_drain_guard(h);
    }

    // Stage one read latency in the finite DMA FIFO. This does not move
    // the RX tag, any SRAM write, or the epoch's all-of completion. The
    // controller still waits for the preceding physical transfer to drain.
    std::uint32_t dma_start(std::uint32_t previous_stop, std::uint32_t launch,
                            std::uint32_t stop, std::uint32_t latency) const {
        if (!previous_stop || previous_stop >= launch) return launch;
        if (frozen_) return previous_stop + 1;
        if (!timed_leases_ || launch >= stop) return launch;
        return launch - std::min(latency, launch - previous_stop - 1);
    }

    Selection select(std::uint32_t stop,std::uint64_t earliest,
                     std::span<const std::size_t> queues,
                     ResultPorts results = ResultPorts::Timed) const
    {
        check_native_stop(stop);
        if (!mixed_floors_.empty()) earliest = std::max(earliest, mixed_floors_.at(stop));
        for (const auto q:queues) earliest=std::max(earliest,port_release(q,stop));
        std::vector<std::uint64_t> available(streams_, std::numeric_limits<std::uint64_t>::max());
        for (std::size_t s=0;s<streams_;++s)
            if (c2cCanUseDataStream(s, lanes_))
                available[s]=std::max({earliest,release(stream_issues_[s],stop,guard_),
                    crossing_release(stream_spans_[s],stop,guard_)});
        // All decoded native ports stay reserved up to the checked stop.
        // Never erase real stream or MEM reservations for a serial lease.
        for (const auto s : mixed_native_streams_)
            available[s] = std::max<std::uint64_t>(available[s], std::uint64_t(stop) + frozen_);
        if (results == ResultPorts::Pinned)
            for (const auto s : result_streams_)
                available[s] = std::max<std::uint64_t>(available[s], std::uint64_t(stop) + 1);
        auto e=*std::min_element(available.begin(),available.end());
        // Losing a DMA lane can turn one contiguous wave into two. For a
        // formerly serial page, wait for a full wave or retain E=C. Never
        // request more endpoints than the physical packet can encode.
        const auto routes = timed_leases_ ? encodableC2cRoutes(lanes_) : lanes_;
        if (!routes) throw std::invalid_argument("no encodable C2C route");
        if (timed_leases_ && e < stop) {
            std::array<std::set<std::size_t>, hw::kHemispheres> destinations;
            for (const auto q : queues)
                destinations.at(q / InstructionControlUnit::kMemQueuesPerHemisphere).insert(q);
            std::size_t width = 1;
            for (const auto& side : destinations) width = std::max(width, side.size());
            width = std::min(width, routes);
            auto sorted = available;
            std::ranges::nth_element(sorted, sorted.begin() + (width - 1));
            e = sorted[width - 1];
        }
        if (e>stop) throw std::invalid_argument("no proved MEM/SR overlap lease before safe stop");
        Selection selected{static_cast<std::uint32_t>(e),{}};
        // Keep a dedicated route on ties. Use drained result ports only
        // when necessary to reach the selected start and lane count.
        for (bool result : {false, true})
            for (std::size_t s=streams_;s-->0 && selected.streams.size()<routes;)
                if (available[s]<=e && result_streams_.contains(s)==result)
                    selected.streams.push_back(static_cast<std::uint16_t>(s));
        if (!forward_only_.empty() && e < stop && !selected.streams.empty() &&
            selected.streams.size() < encodableC2cRoutes(lanes_)) {
            // Fill a complete receive wave at the SAME launch. Partial
            // improvements can leave an entire second wave on a lane.
            std::array<std::set<std::size_t>, hw::kHemispheres> destinations;
            for (auto q : queues)
                destinations.at(q / InstructionControlUnit::kMemQueuesPerHemisphere).insert(q);
            std::size_t width = 0;
            for (const auto& side : destinations) width = std::max(width, side.size());
            if (width <= encodableC2cRoutes(lanes_) && width > selected.streams.size() &&
                width - selected.streams.size() <= forward_only_.size())
                for (auto id = forward_only_.rbegin(); selected.streams.size() < width; ++id)
                    selected.streams.push_back(*id);
        }
        return selected;
    }
    void validate(std::uint32_t launch,std::uint32_t stop,
                  std::span<const std::size_t> queues,
                  std::span<const std::uint16_t> streams) const
    {
        check_native_stop(stop);
        if (!frozen_ && std::max(release(all_issues_,stop,guard_),crossing_release(all_spans_,stop,guard_))>stop)
            throw std::invalid_argument("unsafe overlap stop: computation has no full drain window");
        if (!mixed_floors_.empty() && launch < mixed_floors_.at(stop))
            throw std::invalid_argument("transport crossed an uncertified mixed interval");
        if (launch>stop || streams.empty() || streams.size()>lanes_)
            throw std::invalid_argument("invalid overlap lease domain");
        for (const auto q:queues)
            if (port_release(q,stop)>launch)
                throw std::invalid_argument("overlap lease conflicts with computation MEM port");
        // The loader reconstructs the same choice from the physical
        // destinations. A partial, duplicated or substituted wave cannot
        // claim an extra reverse route. Existing narrower images remain valid.
        if (launch < stop && !forward_only_.empty() &&
            std::ranges::any_of(streams, [&](auto s) { return forward_only_.contains(s); })) {
            const auto proof = select(stop, launch, queues);
            if (proof.launch != launch || !std::ranges::is_permutation(proof.streams, streams))
                throw std::invalid_argument("unproven complementary C2C routes");
        }
        for (const auto s:streams)
            if (s>=streams_ || !c2cCanUseDataStream(s, lanes_) || ((frozen_ || launch < stop) && mixed_native_streams_.contains(s) &&
                                !forward_only_.contains(s)) ||
                    std::max(release(stream_issues_[s],stop,guard_),
                    crossing_release(stream_spans_[s],stop,guard_))>launch)
                throw std::invalid_argument("overlap lease conflicts with computation SR propagation");
    }
private:
#if defined(FTLPU_EXPERIMENTAL_PAGE_HOLD) && defined(FTLPU_EXPERIMENTAL_VXM_COLUMNS)
    // A frozen MXM descriptor is legal, an in-flight SXM is not. Rebuild
    // the actual FIFO trains from the final ICU image. The two byte planes
    // may be on different slices, and a near WriteTap is not a terminal.
    bool prove_held_fifos(const BinaryProgram& p, std::size_t budget) const {
        BinaryProgram control;
        control.max_cycle = p.max_cycle;
        control.hardware = p.hardware;
        for (const auto& q : p.queues)
            if (q.kind == QueueKind::SxmTranspose || q.kind == QueueKind::SxmPermute)
                control.queues.push_back(q);
        if (control.queues.empty()) return false;

        constexpr auto width = sxm_fifo::width;
        constexpr auto boundary = hw::kC2cSxmBoundaryStreamRegisterColumn;
        const auto& topo = hw::config::kStreamTopology;
        const auto flight = 2 * tile_rows_;
        const auto& h = p.hardware;
        using ftlpu::target::StreamFlow;
        using ftlpu::target::StreamRouteKind;
        struct Frame {
            std::uint64_t floor, stop;
            std::array<unsigned char, width> beats{};
        };
        struct Port { std::size_t frame, byte; };
        using Route = std::pair<std::size_t, std::size_t>; // fabric, packed SR
        std::map<Route, std::map<std::uint64_t, Port>> trains;
        constexpr unsigned input = 1, near_write = 4, far_write = 16, tap = 64;
        constexpr unsigned both = input | (input << 1);
        std::vector<Frame> frames;
        const auto timeline = inspect_logical_issues(control, budget);
        for (const auto& q : timeline.queues) {
            std::uint64_t next = 0;
            for (const auto& issue : q.issues) {
                const auto cut = mixed_floors_.upper_bound(issue.cycle);
                if (cut == mixed_floors_.end()) continue;
                const auto op = decode_sxm_command(issue.instruction);
                op.validate_stream_operation();
                if (q.kind != QueueKind::SxmTranspose || q.index >= 2 ||
                    op.opcode != SxmOpcode::FifoTranspose ||
                    op.src_streams.front().stream >= streams_ ||
                    op.dst_streams.front().stream < streams_ ||
                    issue.cycle < next ||
                    issue.cycle + sxm_fifo::execution_cycles + flight > cut->first)
                    throw std::invalid_argument("unproved FIFO issue or tail before a frozen page");
                next = issue.cycle + width;
                if (budget < width) throw LogicalIssueAnalysisLimit();
                budget -= width;
                for (unsigned b = 0; b < 2; ++b) {
                    trains[{q.index, op.src_streams[b].stream}].emplace(
                        issue.cycle, Port{frames.size(), b});
                    trains[{q.index, op.dst_streams[b].stream}].emplace(
                        issue.cycle + sxm_fifo::output_offset, Port{frames.size(), b});
                }
                frames.push_back({cut == mixed_floors_.begin() ? 0 : std::prev(cut)->first,
                                  cut->first});
            }
        }
        if (frames.empty()) return false;
        // Use the target's actual forward/reverse linear path. Reserve even
        // an unused tail through the bridge and the opposite fabric's end.
        if (!hw::config::kSxmUseFifo || h.hemispheres != 2 ||
            h.tile_rows != sxm_fifo::superlanes || h.lanes_per_tile != sxm_fifo::lanes ||
            h.slices_per_hemisphere != hw::kMemSliceColumns ||
            h.banks_per_slice != hw::kMemBanksPerSlice ||
            h.mem_slices_per_register_group != hw::kMemSlicesPerGroup ||
            !separate_weight_routes(topo) || topo.sxm.forward_input.column != boundary ||
            topo.sxm.forward_input.flow != StreamFlow::Forward ||
            topo.sxm.reverse_output.flow != StreamFlow::Reverse ||
            topo.sxm.reverse_output.column != boundary || topo.system_transfers.size() != 2 ||
            flight < boundary + 1 + hw::kSystemStreamRegisterColumns)
            throw std::invalid_argument("unproved FIFO fabric at frozen page");
        std::array<bool,2> bridges{};
        for (const auto& b : topo.system_transfers)
            if (b.source_fabric >= 2 || b.destination_fabric != 1 - b.source_fabric ||
                b.latency_cycles != 1 || std::exchange(bridges[b.source_fabric], true))
                throw std::invalid_argument("unproved FIFO bridge at frozen page");
        for (const auto flow : {StreamFlow::Forward, StreamFlow::Reverse}) {
            std::array<bool, hw::kSystemStreamRegisterColumns - 1> hops{};
            for (const auto& r : topo.routes) {
                if (r.flow != flow) continue;
                const auto a = flow == StreamFlow::Forward ? r.source_column : r.destination_column;
                const auto b = flow == StreamFlow::Forward ? r.destination_column : r.source_column;
                if (a >= hops.size() || b != a + 1 || !r.enabled_by_default ||
                    r.kind != StreamRouteKind::Normal || r.multicast_allowed ||
                    r.latency_cycles != 1 || std::exchange(hops[a], true))
                    throw std::invalid_argument("unproved FIFO link at frozen page");
            }
            if (std::ranges::find(hops, false) != hops.end())
                throw std::invalid_argument("incomplete FIFO path at frozen page");
        }

        // Project only matching MEM macros back to FIFO input/output time.
        // The ordinary calendar independently validates address induction,
        // duplicates, queue occupancy and every unrelated macro in the image.
        constexpr auto ports = InstructionControlUnit::kMemQueuesPerHemisphere;
        for (const auto& q : p.queues) {
            if (q.kind != QueueKind::Mem) continue;
            const auto side = q.index / ports;
            const auto group = q.index % ports / hw::kMemBanksPerSlice / hw::kMemSlicesPerGroup;
            if (side >= 2) throw std::invalid_argument("invalid FIFO MEM fabric");
            for (const auto& c : q.commands) {
                if (!is_macro_schedule_command(c) || c.instruction_kind != InstructionKind::Mem)
                    throw std::invalid_argument("unproved FIFO MEM encoding at frozen page");
                const auto mem = isa::decode_mem_instruction(
                    std::uint64_t(c.words[0]) | (std::uint64_t(c.words[1]) << 32));
                const bool read = mem.opcode != MemOpcode::Write;
                const bool local = mem.stream >= streams_;
                if (read && local) continue;
                const auto path = trains.find({read || local ? side : 1 - side,
                    read || local ? mem.stream : mem.stream + streams_});
                if (path == trains.end()) continue;
                const auto& phases = path->second;
                const auto travel = read || local ? boundary - group : boundary + 2 + group;
                const auto m = decode_macro_schedule_command(c);
                if (!m.inner_count || !m.outer_count || m.inner_count > budget / m.outer_count)
                    throw LogicalIssueAnalysisLimit();
                budget -= m.inner_count * m.outer_count;
                for (std::uint64_t outer = 0; outer < m.outer_count; ++outer)
                    for (std::uint64_t inner = 0; inner < m.inner_count; ++inner) {
                        const auto t = m.start_cycle + outer*m.outer_interval + inner*m.inner_interval;
                        if (!read && t < travel) continue;
                        const auto at = read ? t + travel : t - travel;
                        auto it = phases.upper_bound(at);
                        if (it == phases.begin()) continue;
                        --it;
                        if (at - it->first >= width) continue;
                        auto& frame = frames[it->second.frame];
                        if (mem.delay3 || (read && mem.opcode != MemOpcode::Read) ||
                            (!local && mem.preserve_stream) ||
                            t < frame.floor || t + tile_rows_ > frame.stop)
                            throw std::invalid_argument("unproved FIFO MEM phase at frozen page");
                        const auto bit = (read ? input : !local ? far_write :
                            mem.preserve_stream ? tap : near_write) << it->second.byte;
                        auto& beat = frame.beats[at - it->first];
                        if (beat & bit)
                            throw std::invalid_argument("duplicate FIFO MEM route at frozen page");
                        beat |= static_cast<unsigned char>(bit);
                    }
            }
        }
        for (const auto& frame : frames) {
            bool tail = false;
            for (const auto beat : frame.beats) {
                // Both input bytes are mandatory, including padded rows.
                // A live row ends locally, remotely, or remotely after a tap.
                if (beat == both) {
                    tail = true;
                    continue;
                }
                if (tail || (beat != both*(input | near_write) &&
                             beat != both*(input | far_write) &&
                             beat != both*(input | far_write | tap)))
                    throw std::invalid_argument("incomplete FIFO MEM train at frozen page");
            }
            if (frame.beats.front() == both)
                throw std::invalid_argument("missing FIFO sink at frozen page");
        }
        return true;
    }
#endif
    // RX supplies only reverse (W) streams. The transport validator
    // requires a consuming MEM write at boundary group+1, strictly before
    // the bridge at column 0. Thus no RX segment can reach a forward (E)
    // MXM weight port. With a different topology keep both reservations.
    static bool separate_weight_routes(const ftlpu::target::StreamTopologyDescriptor& t) {
        using namespace ftlpu::target;
        if (t.mxm.weight_input.flow != StreamFlow::Forward ||
            t.c2c.rx_output.flow != StreamFlow::Reverse ||
            t.mem_boundary_columns.size() != hw::kMemGroups + 1 ||
            t.c2c.rx_output.column != hw::kMemGroups ||
            t.mxm.weight_input.column <= t.c2c.rx_output.column) return false;
        for (std::size_t i = 0; i < t.mem_boundary_columns.size(); ++i)
            if (t.mem_boundary_columns[i] != i) return false;
        for (const auto& x : t.system_transfers)
            if (x.kind != StreamSystemTransferKind::PassiveBridge ||
                x.source.flow != StreamFlow::Reverse || x.source.column != 0 ||
                x.destination.flow != StreamFlow::Forward || x.destination.column != 0)
                return false;
        std::array<bool, hw::kMemGroups + 1> reverse{};
        for (const auto& r : t.routes) {
            if (r.flow != StreamFlow::Reverse || r.source_column > hw::kMemGroups) continue;
            if (r.kind != StreamRouteKind::Normal || !r.enabled_by_default ||
                r.multicast_allowed || r.latency_cycles != 1 || !r.source_column ||
                r.destination_column != r.source_column - 1 || reverse[r.source_column])
                return false;
            reverse[r.source_column] = true;
        }
        return std::all_of(reverse.begin() + 1, reverse.end(), [](bool b) { return b; });
    }

    // On the validated HOLD path a column emits into the forward bank
    // at the bridge. RX uses only the reverse bank. The linked page's
    // consuming WRITE at group + 1 prevents the RX value from reaching
    // the bridge. This does not free any input, MEM, FIFO or backend
    // reservation, even when one has the same numerical SR index.
    static bool separate_column_results(const ftlpu::target::StreamTopologyDescriptor& t) {
        using namespace ftlpu::target;
        return separate_weight_routes(t) &&
            t.vxm.output.flow == StreamFlow::Forward && t.vxm.output.column == 0 &&
            t.vxm.input.flow == StreamFlow::Reverse && t.vxm.input.column == 0;
    }

    bool frozen_{false};
    bool timed_leases_{false};
    std::set<std::uint16_t> forward_only_;
    MixedPageFloors mixed_floors_;
    std::set<std::size_t> mixed_native_streams_;
    std::set<std::size_t> result_streams_;
    std::set<std::uint64_t> mxm_stops_;
    std::uint64_t native_begin_{}, terminal_stop_{};
    void check_native_stop(std::uint32_t stop) const {
        if (!mixed_floors_.empty()) {
            if (!mixed_floors_.contains(stop))
                throw std::invalid_argument("undeclared mixed page rendezvous");
            return;
        }
        if (stop > native_begin_ && stop != terminal_stop_ && !mxm_stops_.contains(stop))
            throw std::invalid_argument("overlap stop crosses native compute admission");
    }
    using Span=std::pair<std::uint64_t,std::uint64_t>;
    static std::uint64_t crossing_release(const std::vector<Span>& spans,
                                         std::uint32_t stop,std::uint64_t guard) {
        std::uint64_t result=0;
        for(const auto& [begin,end]:spans)
            if(begin<stop && end>=stop) result=std::max(result,end+guard);
        return result;
    }
    // A span covers consecutive issue cycles only. Repeated VXM configuration
    // tails keep their separate crossing-stop check.
    struct IssueCycles {
        std::vector<Span> runs;
        struct Train { std::uint64_t first, last, stride; };
        std::vector<Train> trains;
        void add(std::uint64_t first, std::uint64_t last, std::uint32_t stride = 1) {
            if (stride > 1) {
                trains.push_back({first, last, stride});
                return;
            }
            if (!runs.empty() && first >= runs.back().first && first <= runs.back().second + 1)
                runs.back().second = std::max(runs.back().second, last);
            else
                runs.emplace_back(first, last);
        }
        void push_back(std::uint64_t cycle) { add(cycle, cycle); }
        void normalize() {
            std::ranges::sort(runs);
            std::size_t size = 0;
            for (const auto run : runs) {
                if (size && run.first <= runs[size - 1].second + 1)
                    runs[size - 1].second = std::max(runs[size - 1].second, run.second);
                else
                    runs[size++] = run;
            }
            runs.resize(size);
        }
    };
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
    // A HOLD freezes both the native sequencer and command wave. A backend
    // launch at t reaches accumulator column c at t + c*result_hop. Without
    // a result write there is no SR injection (Store/AccStore are local).
    // Reserve each returning descriptor from enqueue, including its repeat
    // gaps, through the last column's result. select and validate both add
    // the normal propagation guard, even if a return spans a stop.
    void reserve_result_trains(const MxmProgramImage& image, std::vector<IssueCycles>& uses)
    {
        const auto& p = image.program;
        const auto cfg = mxm_program_config(p);
        const auto base = p.result_stream - streams_;
        // Keep the entire route, including unused high bytes of BF16.
        if (base >= streams_ || streams_ - base < 4)
            throw std::invalid_argument("invalid timed MXM result range");
        for (unsigned b = 0; b < 4; ++b) result_streams_.insert(base + b);
        for (const auto& run : p.runs) {
            if (run.stream != MxmStream::Backend) continue;
            // Address induction changes only the row, never the operation.
            const auto op = rtl::BackendInstruction::decode(run.word, cfg).operation;
            if (op == rtl::BackendOperation::Store || op == rtl::BackendOperation::AccStore)
                continue;
            const auto n = std::uint64_t(run.count) * (run.per_token ? image.rows : 1u);
            const auto last = std::uint64_t(run.start) + (n - 1) * run.interval +
                (cfg.columns - 1) * rtl::Config::result_hop + rtl::Config::backend_latency;
            for (unsigned b = 0; b < 4; ++b)
                uses[base + b].add(run.start - 1, last);
        }
    }
#endif
    static std::uint64_t release(const IssueCycles& issues,
                                 std::uint32_t stop,std::uint64_t guard) {
        const auto next = std::ranges::lower_bound(issues.runs, stop, {}, &Span::first);
        std::uint64_t until = next == issues.runs.begin() ? 0
            : std::min<std::uint64_t>((next - 1)->second, stop - 1) + guard;
        for (const auto& train : issues.trains) {
            if (train.first >= stop) continue;
            const auto limit = std::min<std::uint64_t>(train.last, stop - 1);
            const auto previous = limit - (limit - train.first) % train.stride;
            until = std::max(until, previous + guard);
        }
        return until;
    }
    std::size_t streams_,lanes_;
    std::uint64_t tile_rows_,guard_{};
    IssueCycles all_issues_;
    std::vector<IssueCycles> stream_issues_;
    std::vector<Span> all_spans_;
    std::vector<std::vector<Span>> stream_spans_;
    std::map<std::size_t,IssueCycles> mem_issues_;
    std::map<std::size_t,IssueCycles> long_mem_issues_;

    // A queued delay3 read reaches SL(t) at issue+3*t. The new transport
    // cannot claim any part of the queue until the last SL has executed.
    std::uint64_t port_release(std::size_t q, std::uint32_t stop) const {
        std::uint64_t edge = 0;
        if (const auto it=mem_issues_.find(q); it!=mem_issues_.end())
            edge = release(it->second,stop,tile_rows_);
        if (const auto it=long_mem_issues_.find(q); it!=long_mem_issues_.end())
            edge = std::max(edge,release(it->second,stop,1+3*(tile_rows_-1)));
        return edge;
    }
};
} // namespace ftlpu::software::runtime
