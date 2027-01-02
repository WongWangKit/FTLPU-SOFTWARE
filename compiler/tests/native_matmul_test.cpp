#include "ftlpu/compiler/Native/resident_ffn_schedule.hpp"
#include "ftlpu/compiler/Native/resident_matmul_ports.hpp"
#include "ftlpu/compiler/Native/mxm_run_compression.hpp"
#include <iostream>
#include <tuple>

using namespace ftlpu;
namespace mm = ftlpu::compiler::matmul;
using Op = rtl::BackendOperation;
using Format = rtl::WeightFormat;

static void check(bool ok, const char* msg)
{
    if (!ok) throw std::runtime_error(msg);
}

template<class F> void reject(F fn)
{
    try { fn(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid MatMul accepted");
}

static auto issues(const MxmProgram& p, unsigned rows, bool buf)
{
    std::vector<std::tuple<unsigned, MxmStream, unsigned>> result;
    for (const auto& r : p.runs)
        for (unsigned i=0; i<mxm_issue_count(r,rows); ++i)
            result.emplace_back(mxm_issue_edge(r,i,rows), r.stream,
                                mxm_run_word(r,i,buf,mxm_program_config(p),rows));
    std::sort(result.begin(),result.end());
    return result;
}

static void test_compression()
{
    using S = MxmStream;
    MxmProgram p;
    const auto acc = rtl::BackendInstruction{Op::AccStore, 10, false}.encode({});
    for (unsigned i=0; i<7; ++i) {
        auto t = 9+i*32;
        p.runs.push_back({S::Load,t,1,1,0});
        p.runs.push_back({S::Dequant,t,32,1,0});
        p.runs.push_back({S::Parameter,t,1,1,2});
        p.runs.push_back({S::Compute,t+37,1,1,16});
        p.runs.push_back({S::Backend,t+60,1,1,acc,1});
    }
    const auto original = p;
    auto ids = mm::compress_mxm_runs(p);
    check(p.runs.size()==5 && ids[34]==4 && p.runs[1].count==224 &&
          p.runs[4].interval==32 && !p.runs[4].address_step, "cross-tile compression");
    auto encoded = encode_mxm_program_image({p,1,false});
    auto decoded = decode_mxm_program_image(encoded);
    check(issues(original,1,false)==issues(decoded.program,1,false), "round trip issues");
    mm::compress_mxm_runs(p);
    check(encoded==encode_mxm_program_image({p,1,false}), "unstable compression");
    p.runs = {{S::Load,1,1,1,0},{S::Load,3,1,1,2},{S::Load,5,1,1,0},
              {S::Backend,10,2,1,acc,-1},{S::Backend,12,2,1,acc,-1},
              {S::Compute,20,1,2,16,0,true,true},{S::Compute,30,1,2,16,0,true,true},
              {S::Dequant,42,4,1,0},{S::Dequant,47,4,1,0}};
    const auto before=p;
    mm::compress_mxm_runs(p);
    check(p.runs.size()==5 && p.runs[0].outer_buffer_toggle && p.runs[0].outer_count==3 &&
          p.runs[1].outer_count==2 && p.runs[1].outer_address_step==0 &&
          p.runs[2].per_token && p.runs[3].per_token && p.runs[4].outer_interval==5 &&
          issues(p,3,true)==issues(before,3,true),
          "buffer alternation, row binding, gaps or address reset lost");
    p.runs.clear();
    for (unsigned i=0; i<7; ++i) {
        p.runs.push_back({S::Compute,10+i*33,8,2,16+(i%2)});
        p.runs.push_back({S::Backend,90+i*33,8,2,acc+4*i,-1});
    }
    const auto tiled=p;
    const auto map=mm::compress_mxm_runs(p);
    check(p.runs.size()==2 && map.at(12)==0 && map.at(13)==1 &&
          p.runs[0].outer_buffer_toggle && p.runs[0].outer_count==7 &&
          p.runs[1].outer_address_step==1 && p.runs[1].outer_interval==33 &&
          issues(p,1,false)==issues(tiled,1,false),"cross-tile outer induction");
    const auto packed=encode_mxm_program_image({p,1,false});
    mm::compress_mxm_runs(p);
    check(packed==encode_mxm_program_image({p,1,false}),"unstable outer compression");
    p.runs={{S::Compute,1,3,1,16},{S::Compute,9,3,1,19},{S::Compute,17,3,1,18,0,false,true}};
    mm::compress_mxm_runs(p);
    check(p.runs.size()==3,"different activation or task binding folded");
    p.runs={{S::Backend,10,2,1,acc,-1},{S::Backend,12,2,1,acc-8,-1}};
    mm::compress_mxm_runs(p);
    check(p.runs.size()==1 && p.runs[0].count==4 && p.runs[0].address_step==-1,
          "signed induction");
    reject([&]{p.runs={{S::Dequant,5,3,2,0},{S::Dequant,6,2,2,0}}; mm::compress_mxm_runs(p);});
    reject([&]{p.runs={{S::Load,1,1,1,0,1}}; mm::compress_mxm_runs(p);});
    reject([&]{p.runs={{S::Compute,UINT32_MAX,2,1,16}}; mm::compress_mxm_runs(p);});
}

int main() try
{
    test_compression();
    constexpr auto w = mm::tile;
    using Ports = compiler::native::ResidentMxmPorts;
    Ports::choose(false).verify(20,false);
    Ports::choose(true).verify(24,true);
    reject([] { Ports::choose(false).verify(32,true); });
    reject([] { Ports::choose(true).verify(23,true); });
    reject([] { Ports{6, 0, 1, 16}.verify(32,false); });
    reject([] { Ports{8, 10, 11, 17}.verify(32,true); });
    static_assert(mm::swiglu_capacity(1) * 2 == kVxmProgramMaxRuns);
    static_assert(mm::swiglu_capacity(1024) == mm::swiglu_capacity(1023));
    const compiler::native::SwiGLURelease release{250, 350};
    check(release.next_projection(10, 100, false) == 150 &&
          release.next_projection(10, 100, true) == 350, "SwiGLU MEM and raw weight release");
    for (bool quantized : {true, false}) {
        const compiler::native::ResidentGateUp cost{3, 2, 7, quantized, quantized, true, true, true};
        const auto selected = cost.choose_batch();
        for (unsigned candidate=1; candidate<=cost.groups; ++candidate)
            check(cost.estimate(selected) <= cost.estimate(candidate), "Gate/Up batch cost");
    }
    const mm::Shape dims{3, 2*w+1, 3*w+5, w};
    check(dims.tile_count() == 12 && dims.live_k(2) == 1 && dims.live_n(3) == 5, "ragged panel");
    check(dims.local_units(2, 2, 1) == 1 && dims.local_units(2, 2, 6) == 2, "weight slot capacity");
    const mm::WeightLayout layout(dims);
    mm::Constraints balanced;
    balanced.packing = mm::Packing::Balanced;
    mm::Constraints capped;
    capped.max_panels = 1;
    const mm::Resources slot{9*w, 8*w, w};
    check(layout.panel_rows() == 3*w && layout.weight_rows() == 12*w &&
          mm::plan(layout, slot, balanced).page_rows == 6*w &&
          mm::plan(layout, slot).page_rows == 9*w && mm::plan(layout, slot, capped).page_rows == 3*w,
          "physical page split");
    const auto split = mm::plan(layout, {2*w+1, 8*w, w}, balanced);
    const auto page = split.page(1);
    check(split.page_count() == 6 && split.keep_acc && split.page_rows == 2*w &&
          page.first_panel() == 0 && page.panel_end() == 2 &&
          page.k_tiles(0).begin == 2 && page.k_tiles(0).end == 3 &&
          page.k_tiles(1).begin == 0 && page.k_tiles(1).end == 1, "K page crosses N");
    reject([&] { split.page(6); });
    reject([&] { page.k_tiles(2); });
    mm::Constraints graph;
    graph.packing = mm::Packing::Striped;
    graph.parallel_columns = graph.allow_bands = graph.can_retain_acc = true;
    graph.weight_streams = 2;
    const mm::WeightLayout striped({w, 17*w, 4*w, w}, 8);
    mm::Resources chip{12*w/8, 6*w, w, 2, 2};
    const auto band = mm::plan(striped, chip, graph);
    check(band.local_units == 2 && band.paired && band.long_bands && band.split_k &&
          band.keep_acc && band.band_columns == 4*w && band.k_tiles_per_page == 6,
          "paired K bands");
    reject([&] { band.page(0); });
    reject([&] { band.planar_page_columns(chip.bank_rows); });
    // One K tile allows more N panels than a full-M FP32 plane can
    // drain to one bank. Half M needs no such split.
    const auto wide = mm::plan(mm::WeightLayout({w,w,17*w,w},8),chip,graph);
    const auto smallM = mm::plan(mm::WeightLayout({w/2,w,17*w,w},8),chip,graph);
    check(!wide.split_k && !smallM.split_k &&
          wide.columns_per_page==24*w && wide.planar_page_columns(chip.bank_rows)==12*w &&
          smallM.planar_page_columns(chip.bank_rows)==24*w &&
          wide.planar_page_columns(chip.bank_rows-1)==10*w &&
          wide.planar_page_columns(w)==2*w, "N pages limited by a single planar bank");
    reject([&] { wide.planar_page_columns(w-1); });
    chip.bank_rows = 3*w;
    check(mm::plan(striped, chip, graph).k_tiles_per_page == 3, "activation pressure");
    graph.segmented_input = true;
    check(mm::plan(striped, chip, graph).k_tiles_per_page == 6, "direct input");
    graph.weight_streams = 1;
    check(!mm::plan(striped, chip, graph).paired, "insufficient parallel streams");
    const auto rows = mm::plan(mm::WeightLayout({2*w, 2*w, 6*w, w}), {4*w, 8*w, w});
    const auto order = rows.traversal(rows.page_count(), true, 16*w+1);
    check(order.page_first && order.at(1).row == 1 && order.at(1).page == 0 &&
          !rows.traversal(3, true, 16*w).page_first && !rows.traversal(3, false, 32*w).page_first,
          "reuse weights only if profitable and legal");
    const mm::UnitMap units{2,2};
    check(units.unit(1,3) == 3 && units.successor(false,0,2,true,false,true) == mm::Prefetch::Drain &&
          units.successor(true,0,2,true,false,true) == mm::Prefetch::NextUnit &&
          units.successor(true,0,2,false,true,true) == mm::Prefetch::PairedEgress &&
          units.successor(true,1,2,true,false,false) == mm::Prefetch::NextK, "unit ownership");
    const auto paired = mm::ColumnOrder::select(w,8*w,8*w,2,2*w,2*w);
    const auto decode = mm::ColumnOrder::select(w,8*w,8*w,1,2*w,2*w);
    const auto tail = mm::ColumnOrder::select(w,8*w,3*w,1,2*w,2*w);
    check(paired.logical(w) == 2*w && decode.logical(w) == 4*w && !tail.span,
          "column layout selection");
    for (const auto order : {paired, decode, tail})
        for (int64_t c=0;c<8*w;++c)
            check(order.physical(order.logical(c)) == c, "inverse head permutation");
    const mm::Planes a{3,0,2};
    check(!a.conflicts({4,1}) && a.conflicts({4,1},true) && a.conflicts({4,0}) &&
          !a.conflicts({5,0}), "MEM route conflicts");
    const mm::Accumulator acc{w+4,4,w};
    check(acc.address(1) == 4, "dynamic accumulator");
    reject([&] { acc.address(2); });
    check(mm::WeightLayout(dims, 2).weight_rows() == 6*w, "striped weights");
    check(mm::Reduction{false, true}.part(0, 2).backend() == Op::AccStore &&
          mm::Reduction{true, false}.part(0, 1).backend() == Op::Store, "page boundaries");
    reject([&] { mm::plan(layout, {w-1, w, w}); });
    reject([] { mm::Shape invalid{1, 0, 1, w}; });
    const Op expected[] = {Op::Store, Op::AccStore, Op::AccOut};
    for (auto format : {Format::Bf16Direct, Format::Int8, Format::Fp8E4M3Fn}) {
        const bool raw = format == Format::Bf16Direct;
        MxmProgram program;
        for (unsigned k = 0; k < 3; ++k) {
            const unsigned at = 8 + k*(2*w+128);
            const auto first = program.runs.size();
            const auto result = mm::append(program, {raw ? 0u : at, at+1, at+w+16, 3, 8,
                k == 1, mm::Reduction{k == 0, k == 2}.backend(), 2, k == 2, format,
                raw ? mm::Scale::None : mm::Scale::TileBf16});
            const auto& runs = program.runs;
            // FP8 refreshes the BF16 scale for every 32 columns. The
            // next panel follows the last group, even on wider targets.
            const bool grouped = format == Format::Fp8E4M3Fn && w > 32;
            const unsigned groups = grouped ? w/32 : 1;
            const unsigned width = w/groups;
            check(runs.size() == first + (raw ? 4 : 3 + 2*groups), "incorrect run budget");
            const auto& load = runs[first + (!raw && !grouped)];
            check(load.stream == MxmStream::Load && load.start == at+1 && load.count == 1,
                  "one matrix panel per load");
            for (unsigned g = 0; g < groups; ++g) {
                const bool bank = !raw && ((k*groups+g)%2 != 0);
                if (!raw) {
                    const auto& scale = runs[grouped ? first+1+g*2 : first];
                    const auto param = rtl::ParamLoadInstruction::decode(scale.word);
                    check(scale.stream == MxmStream::Parameter && scale.count == 1 &&
                          scale.start == at+g*width && param.parameter_buffer == bank &&
                          param.scale_mode == rtl::WeightScaleMode::Bf16, "scale slot");
                }
                const auto& dq = runs[grouped ? first+2+g*2 : first+(raw ? 1 : 2)];
                const auto formatWord = rtl::DequantInstruction::decode(dq.word);
                check(dq.stream == MxmStream::Dequant && dq.start == at+1+g*width &&
                      dq.count == width && dq.interval == 1 &&
                      formatWord.format == format && formatWord.parameter_buffer == bank,
                      "weight sweep");
            }
            const auto& out = runs.back();
            const auto b = rtl::BackendInstruction::decode(mxm_run_word(out, 2, false, {}), {});
            check(out.start == result.compute + mm::backend_offset() && b.address == 4 &&
                  b.operation == expected[k] && b.bf16 == (k == 2), "ACC continuity");
        }
        validate_mxm_program(program);
    }
    MxmProgram resident;
    mm::append_parameter(resident, 4, rtl::WeightScaleMode::Fp32, false);
    for (unsigned i = 0; i < 2; ++i)
        mm::append_panel(resident, 8+i*(w+128), 2, 32, Format::Int8, {true, true}, false);
    validate_mxm_program(resident);
    check(resident.runs.size() == 9 && rtl::ParamLoadInstruction::decode(resident.runs[0].word)
          .scale_mode == rtl::WeightScaleMode::Fp32, "shared resident scale");
    MxmProgram task;
    mm::append_panel(task, 8, 1, 32, Format::Bf16Direct, {true, true}, true, true);
    validate_mxm_program(task, 3, true);
    check(task.runs[0].task_weight_buffer && task.runs[2].per_token && task.runs[3].per_token &&
          rtl::ComputeInstruction::decode(mxm_run_word(task.runs[2], 0, true, {})).weight_buffer,
          "task bindings");
    for (auto blocks : {2u, 3u, w+1}) {
        MxmProgram stripe;
        mm::append_single_row_stripe(stripe, 8, w+128, blocks, mm::Axis::K, {true, true});
        validate_mxm_program(stripe, 1, true);
        check(stripe.runs.size() == blocks + (blocks > 2 ? 5 : 4), "affine runs");
        uint64_t end = 0;
        for (const auto& run : stripe.runs) {
            if (run.stream != MxmStream::Dequant) continue;
            check(end <= run.start, "Dequant runs must not interleave");
            end = run.start + uint64_t(run.count-1)*run.interval + 1;
        }
        unsigned retired = 0;
        for (const auto& run : stripe.runs) {
            if (run.stream != MxmStream::Backend) continue;
            for (unsigned i = 0; i < run.count; ++i, ++retired) {
                const auto b = rtl::BackendInstruction::decode(mxm_run_word(run, i, true, {}), {});
                const bool last = retired + 1 == blocks;
                check(b.address == 0 && b.bf16 == last && !run.per_token &&
                      b.operation == (retired == 0 ? Op::Store : last ? Op::AccOut : Op::AccStore),
                      "K stripe must reduce to one address");
            }
        }
        check(retired == blocks, "incomplete K stripe");
    }
    // Parameter bank and weight bank are independent in the native ISA.
    for (auto format : {Format::Int8,Format::Bf16Direct}) {
        mm::ResidentTimeline clock{64};
        MxmProgram streamed;
        if (format==Format::Int8) mm::append_parameter(streamed,60,rtl::WeightScaleMode::Fp32,false);
        unsigned previous = 0;
        for (unsigned i=0;i<5;++i) {
            auto launch = clock.next(3,format,{i==0,i==4},true);
            check(launch.buffer==bool(i%2) && launch.interval==1, "bad resident buffer/row cadence");
            check(!i || (launch.load_cycle<=previous && launch.load_cycle==64+i*w),
                  "weight stream must overlap compute");
            previous=launch.compute_cycle;
            mm::append(streamed,launch);
        }
        validate_mxm_program(streamed,1,false);
        // With one extra activation row the two ACC sweeps can hit
        // the same bank even though the alternating weight banks are free.
        // Derive the earliest safe phase independently, row by row.
        for (unsigned rows = 1; rows <= w+7; ++rows) {
            mm::ResidentTimeline phases{64};
            unsigned prev = 0;
            for (unsigned i=0; i<8; ++i) {
                const auto t=phases.next(rows,format,{i==0,i==7},true);
                if (i) {
                    const auto write=prev + rtl::Config::read_to_write;
                    auto conflicts = [&](uint64_t read) {
                        for (unsigned row=0; row<rows; ++row) {
                            const auto at=read+row;
                            if (at>=write && at<write+rows &&
                                row%rtl::Config::accumulator_banks==
                                    (at-write)%rtl::Config::accumulator_banks) return true;
                        }
                        return false;
                    };
                    const auto earliest = std::max<uint64_t>(
                        prev + std::max<uint64_t>(rows, rtl::Config::read_to_write + 1),
                        t.load_cycle + mm::panel_lead(format));
                    auto expected=earliest;
                    while(conflicts(expected)) ++expected;
                    check(t.compute_cycle==expected, "resident panel must select first legal ACC bank phase");
                }
                prev=t.compute_cycle;
            }
        }
        mm::ResidentTimeline badAddress{64};
        reject([&]{badAddress.next(w,format,{true,false},true,UINT16_MAX+1u);});
        for (unsigned rows : {w, w+7}) {
            mm::ResidentTimeline timeline{64};
            unsigned readEnd[2]{};
            for (unsigned i=0;i<6;++i) {
                const auto t=timeline.next(rows,format,{i==0,i==5},true);
                const auto firstWrite=t.load_cycle+mm::panel_lead(format)-w;
                check(firstWrite>=readEnd[t.buffer], "early reuse of live weight bank");
                if (rows==w)
                    check(t.load_cycle==64+i*w && t.compute_cycle==64+i*w+mm::panel_lead(format),
                          "full-width MXM panels must not bubble at bank reuse");
                readEnd[t.buffer]=t.compute_cycle+rows;
            }
        }
    }
    // All tail heights must also respect the single-ported ACC banks
    // when a weight buffer cannot be reused on the nominal load edge.
    for (unsigned rows=1;rows<=w;++rows) {
        mm::ResidentTimeline timeline{64};
        unsigned write = 0;
        for (unsigned k=0;k<8;++k) {
            auto t=timeline.next(rows,Format::Int8,{k==0,k==7},false);
            if (k && t.compute_cycle<write+rows)
                check(t.compute_cycle>=write &&
                      (t.compute_cycle-write)%rtl::Config::accumulator_banks!=0,
                      "ACC read collides with partial stripe writeback");
            write=t.compute_cycle+rtl::Config::read_to_write;
        }
    }
    MxmProgram outputs;
    mm::append_single_row_stripe(outputs, 8, w+128, 3, mm::Axis::N, {false, true});
    validate_mxm_program(outputs, 1, false);
    const auto& out = outputs.runs.at(3);
    check(out.stream == MxmStream::Backend && out.count == 3 && out.address_step == 1 &&
          !out.per_token && rtl::BackendInstruction::decode(out.word, {}).operation == Op::AccOut,
          "N stripe must advance the accumulator");
    mm::Launch bad{0, 4, w+16, 2, 8, false, Op::Store, 0, false, Format::Int8, mm::Scale::None};
    reject([&] { mm::append(task, bad); });
    bad.format = Format::Bf16Direct;
    bad.accumulator_row = rtl::Config{}.accumulator_depth - 1;
    reject([&] { mm::append(task, bad); });
    bad.accumulator_row = 0;
    bad.interval = UINT32_MAX;
    reject([&] { mm::append(task, bad); });
    check(task.runs.size() == 4, "rejected launch modified the program");
    std::cout << "PASS native MatMul, width=" << w << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
