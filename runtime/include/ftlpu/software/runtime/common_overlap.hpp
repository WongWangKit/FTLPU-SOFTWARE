#pragma once

#include "ftlpu/software/runtime/issue_inspector.hpp"
#include "ftlpu/core/instruction_codec.hpp"
#include "ftlpu/software/runtime/native_issue_window.hpp"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <span>
#include <stdexcept>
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
        if (!program.native_compute_images.empty() && program.max_cycle) {
            const bool mxm_only = std::ranges::all_of(program.native_compute_images,
                [](const auto& image) { return image.kind == NativeComputeImage::Kind::Mxm; });
            std::uint64_t last = 0;
            visit_native_issue_windows(program, [&](const char*, auto, auto, auto end) {
                last = std::max(last, end);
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
                // Reserve each port for the entire native phase, including
                // repeat gaps. Transport uses westbound byte streams. Weight
                // port IDs are local, so reserve them in either orientation.
                const auto reserve = [&](std::size_t base, std::size_t width) {
                    if (base >= streams_ || width > streams_ - base)
                        throw std::invalid_argument("invalid native MXM stream range");
                    for (std::size_t i = 0; i < width; ++i) {
                        if (mixed_floors_.empty()) stream_issues_[base+i].add(native_begin_, last);
                        else mixed_native_streams_.insert(base+i);
                    }
                };
                for (const auto& image : program.native_compute_images) {
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
                    // Keep every byte of each BF16/FP32 column stream unavailable
                    // for asynchronous weight traffic. This is in addition
                    // to the actual MEM/SXM issues and the MXM reservations.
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
                            if (frozen_) {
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
                            for (const auto& c : run.command.columns->columns) {
                                if (!c.active) continue;
                                for (const auto* arg : {&c.lhs, &c.rhs})
                                    if (arg->source == VxmColumnSource::Stream)
                                        reserve(2 * arg->index, 2 * vxm_column_pairs(arg->format));
                                if (c.emit) reserve(2 * c.output_pair, 2 * vxm_column_pairs(c.output));
                            }
                        }
                    }
#endif
                    if (image.kind != NativeComputeImage::Kind::Mxm) continue;
                    const auto mxm = decode_mxm_program_image(image.words);
                    const auto& p = mxm.program;
                    reserve(p.weight_q_stream, 1);
                    reserve(rtl::Config::raw_weight_lo, 1);
                    reserve(rtl::Config::raw_weight_hi, 1);
                    for (auto stream : p.parameter_streams) reserve(stream, 1);
                    if (p.result_stream >= streams_)
                        reserve(p.result_stream - streams_, 4);
                    for (const auto& run : p.runs) if (run.stream == MxmStream::Compute) {
                        const auto stream = rtl::ComputeInstruction::decode(run.word).activation_stream;
                        if (stream >= streams_) reserve(stream - streams_, 2);
                    }
                }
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
                if (frozen_ && run.delay3)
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
                if (frozen_ && m.delay3)
                    long_mem_issues_[q.index].push_back(issue.cycle);
                packed(m.stream);
                break;
            }
            case InstructionKind::Vxm:
                (void)decode_vxm_topk_command(c);
                throw std::invalid_argument("cannot prove transport overlap across a TOPK reduction");
            case InstructionKind::Sxm: {
                if (frozen_ && issue.cycle < mixed_floors_.rbegin()->first)
                    throw std::invalid_argument("unproved SXM tail before a frozen page");
                const auto op = decode_sxm_command(c);
                for (auto id : op.src_streams) packed(id.stream);
                for (auto id : op.dst_streams) packed(id.stream);
                break;
            }
            default: throw std::invalid_argument("unproved computation resource in overlap image");
            }
        }
        all_issues_.normalize();
        for (auto& v:stream_issues_) v.normalize();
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

    Selection select(std::uint32_t stop,std::uint64_t earliest,
                     std::span<const std::size_t> queues) const
    {
        check_native_stop(stop);
        if (!mixed_floors_.empty()) earliest = std::max(earliest, mixed_floors_.at(stop));
        for (const auto q:queues) earliest=std::max(earliest,port_release(q,stop));
        std::vector<std::uint64_t> available(streams_);
        for (std::size_t s=0;s<streams_;++s)
            available[s]=std::max({earliest,release(stream_issues_[s],stop,guard_),
                crossing_release(stream_spans_[s],stop,guard_)});
        // All decoded native ports stay reserved up to the checked stop.
        // Never erase real stream or MEM reservations for a serial lease.
        for (const auto s : mixed_native_streams_)
            available[s] = std::max<std::uint64_t>(available[s], std::uint64_t(stop) + frozen_);
        const auto e=*std::min_element(available.begin(),available.end());
        if (e>stop) throw std::invalid_argument("no proved MEM/SR overlap lease before safe stop");
        Selection selected{static_cast<std::uint32_t>(e),{}};
        // Earliest E, then most lanes, then fixed high-to-low stream order.
        for (std::size_t s=streams_;s-->0 && selected.streams.size()<lanes_;)
            if (available[s]<=e) selected.streams.push_back(static_cast<std::uint16_t>(s));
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
        for (const auto s:streams)
            if (s>=streams_ || ((frozen_ || launch < stop) && mixed_native_streams_.contains(s)) ||
                    std::max(release(stream_issues_[s],stop,guard_),
                    crossing_release(stream_spans_[s],stop,guard_))>launch)
                throw std::invalid_argument("overlap lease conflicts with computation SR propagation");
    }
private:
    bool frozen_{false};
    MixedPageFloors mixed_floors_;
    std::set<std::size_t> mixed_native_streams_;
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
