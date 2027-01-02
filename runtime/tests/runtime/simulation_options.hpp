#pragma once

#include "ftlpu/software/runtime/fast_compatibility.hpp"
#include "ftlpu/software/runtime/model_session.hpp"
#include <charconv>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string_view>

struct Resident;

namespace ftlpu::software::runtime::test {

using HostClock = std::chrono::steady_clock;

struct ReportOptions {
    Resident* resident{};
    std::string kv_prefix;
    std::string path;
    bool profile{}, fast{};
    std::optional<std::uint64_t> macs;
};

inline void write_activity(std::ostream& out, const ftlpu::UnitActivity& a,
                           const OnlinePerformance& p) {
    using ftlpu::hw::kMxmsPerHemisphere;
    if (a.ticks != p.total_cycles())
        throw std::logic_error("unit activity does not cover the output-ready window");
    out << ",\"units\":{";
    bool first = true;
    auto unit = [&](const std::string& name, const ftlpu::BusyIntervals& busy) {
        if (busy.end > a.ticks || busy.cycles > a.ticks)
            throw std::logic_error("unit busy time exceeds window");
        if (!first) out << ',';
        first = false;
        out << '"' << name << "\":{\"busy\":" << busy.cycles
            << ",\"idle\":" << a.ticks - busy.cycles
            << ",\"intervals\":" << busy.intervals << '}';
    };
    std::uint64_t mxm = 0, vxm = 0;
    for (std::size_t side = 0; side < a.mem.size(); ++side) {
        const std::string suffix = side == 0 ? ".E" : ".W";
        for (std::size_t i = 0; i < p.mxm_units / a.mem.size(); ++i) {
            const auto index = side * kMxmsPerHemisphere + i;
            const auto name = "MXM" + suffix + std::to_string(i);
            unit(name, a.mxm.at(index));
            unit(name + ".Compute", a.compute.at(index));
            mxm += a.compute[index].cycles;
        }
        unit("MEM" + suffix, a.mem[side]);
        unit("SXM" + suffix, a.sxm[side]);
        unit("SR" + suffix, a.sr[side]);
        unit("DMA" + suffix, a.dma[side]);
    }
    unit("VXM", a.vxm);
    for (std::size_t i = 0; i < a.arithmetic.size(); ++i) {
        unit("VXM.C" + std::to_string(i), a.arithmetic.at(i));
        vxm += a.arithmetic[i].cycles;
    }
    for (std::size_t i = 0; i < a.sfu.size(); ++i) {
        unit("VXM.SFU" + std::to_string(i), a.sfu[i]);
        vxm += a.sfu[i].cycles;
    }
    if (mxm != p.compute.mxm_slots || vxm != p.compute.vxm_slots)
        throw std::logic_error("unit interval union differs from runtime slot counts");
    out << '}';
}

inline void write_report(const ReportOptions& options, const ModelSessionStats& stats,
                         const ExecutableHardwareConfig& hw,
                         const ftlpu::C2cDmaSystem& system,
                         const ftlpu::UnitActivity& activity,
                         bool trace, HostClock::duration prepare, HostClock::duration execution,
                         HostClock::duration output, HostClock::duration csv) {
    const auto& p = stats.online;
    if (!p.launches || !p.start || p.ready <= *p.start || p.end < p.ready ||
        p.invocation_cycles != stats.main_physical_cycles || p.invocation_cycles > p.total_cycles() ||
        stats.host_operations || stats.c2c_egress_cycles < stats.state_page_out_cycles +
            p.retained_cycles + (p.end - p.ready))
        throw std::logic_error("incomplete device-only performance window");
    const auto& c = p.compute;
    const auto peak = std::uint64_t(hw.mxm_rows) * hw.mxm_columns;
    if (options.macs && *options.macs > c.mxm_slots * peak)
        throw std::invalid_argument("logical MACs exceed observed compute capacity");
    std::ostringstream out;
    out << std::setprecision(17);
    const auto window = [&](std::uint64_t cycles) {
        out << "{\"cycles\":" << cycles;
        const auto rate = [&](const char* key, std::uint64_t slots, std::uint64_t units) {
            out << ",\"" << key << "\":";
            if (cycles && units) out << double(slots) / (double(units) * cycles);
            else out << "null";
        };
        rate("mxm", c.mxm_slots, p.mxm_units);
        rate("vxm", c.vxm_slots, p.vxm_units);
        rate("useful_mac", options.macs.value_or(0), options.macs ? peak * p.mxm_units : 0);
        out << "}";
    };
    out << "{\"mode\":\"" << (options.fast ? "fast" : "full") << "\"";
    if (options.fast) out << ",\"numerical_validation\":false";
    if (*p.start == 0 && activity.ticks) write_activity(out, activity, p);
    else if (options.fast) throw std::logic_error("Fast requires a complete input-to-output window");
    out << ",\"trace\":" << (trace ? "true" : "false")
        << ",\"detailed_dma\":" << (ftlpu::AxiProfile::distributed ? "true" : "false")
        << ",\"mxm_units\":" << p.mxm_units << ",\"vxm_units\":" << p.vxm_units
        << ",\"logical_macs\":" << (options.macs ? std::to_string(*options.macs) : "null")
        << ",\"mxm_slot_cycles\":" << c.mxm_slots << ",\"vxm_slot_cycles\":" << c.vxm_slots
        << ",\"cycles\":{\"start\":" << *p.start << ",\"ready\":" << p.ready
        << ",\"invocations\":" << p.launches << ",\"invocation_cycles\":" << p.invocation_cycles
        << ",\"logical\":" << stats.main_logical_cycles
        << ",\"page_wait\":" << c.page_wait << ",\"idle_page_wait\":" << c.idle_page_wait
        << ",\"ingress\":" << stats.c2c_ingress_cycles
        << ",\"weights_outside\":" << stats.weight_page_initial_wait_cycles + stats.weight_page_boundary_wait_cycles
        << ",\"startup\":" << stats.instruction_startup_cycles
        << ",\"program_load\":" << stats.instruction_load_cycles
        << ",\"program_start\":" << stats.instruction_startup_cycles - stats.instruction_load_cycles
        << ",\"state_out\":" << stats.state_page_out_cycles + p.retained_cycles
        << ",\"diagnostic_readback\":" << p.end - p.ready
        << ",\"internal_readback\":" << stats.c2c_egress_cycles - stats.state_page_out_cycles
                                      - p.retained_cycles - (p.end - p.ready)
        << "},\"wall\":";
    window(p.total_cycles());
    out << ",\"net\":";
    window(p.net_cycles());
    out << ",\"host\":{\"prepare_ns\":" << std::chrono::duration_cast<std::chrono::nanoseconds>(prepare).count()
        << ",\"output_ns\":" << std::chrono::duration_cast<std::chrono::nanoseconds>(output).count()
        << ",\"execution_ns\":"
        << std::chrono::duration_cast<std::chrono::nanoseconds>(execution).count()
        << ",\"csv_ns\":" << std::chrono::duration_cast<std::chrono::nanoseconds>(csv).count();
    const auto& profile = system.chip().host_profile();
    if (profile.enabled) {
        out << ",\"jumps\":" << system.jump_count()
            << ",\"skipped_cycles\":" << system.skipped_cycles()
            << ",\"execution_skipped_cycles\":" << system.execution_skipped_cycles()
            << ",\"deferred_mem_edges\":" << system.chip().icu().deferred_mem_edges()
            << ",\"scheduled_wakes\":" << system.chip().icu().scheduled_wakes()
            << ",\"batched_issues\":" << system.chip().icu().batched_issues()
            << ",\"ddr_quiet_cycles\":" << system.ddr4().quiet_cycles();
#if FTLPU_DETAILED_DMA
        out << ",\"dma_quiet_cycles\":" << system.dma(ftlpu::Hemisphere::East).quiet_cycles()
            + system.dma(ftlpu::Hemisphere::West).quiet_cycles();
#endif
        out << ",\"ticks\":" << profile.ticks << ",\"loader_ns\":" << profile.loader_ns
            << ",\"dispatch_ns\":" << profile.dispatch_ns << ",\"routing_ns\":" << profile.routing_ns
            << ",\"mxm_ns\":" << profile.mxm_ns << ",\"vxm_ns\":" << profile.vxm_ns
            << ",\"commit_ns\":" << profile.commit_ns << ",\"ddr_ns\":" << profile.ddr_ns
            << ",\"mem_ns\":" << profile.mem_ns << ",\"sxm_ns\":" << profile.sxm_ns
            << ",\"c2c_ns\":" << profile.c2c_ns << ",\"routes_ns\":" << profile.routes_ns
            << ",\"fabric_ns\":" << profile.fabric_ns << ",\"end_ns\":" << profile.end_ns
            << ",\"mxm_idle_entry_ns\":" << profile.mxm_idle_entry_ns
            << ",\"vxm_idle_entry_ns\":" << profile.vxm_idle_entry_ns
            << ",\"mxm_idle_entries\":" << profile.mxm_idle_entries
            << ",\"vxm_idle_entries\":" << profile.vxm_idle_entries;
    }
    std::ofstream file(options.path);
    if (!(file << out.str() << "}}\n" << std::flush))
        throw std::runtime_error("cannot write online statistics to " + options.path);
}

inline ReportOptions parse_simulation_options(int& argc, char**& argv, Resident* resident = nullptr) {
    ReportOptions report;
    report.resident = resident;
    bool mode_set = false;
    while (argc > 1) {
        const std::string_view arg(argv[1]);
        if (arg == "--profile-host") report.profile = true;
        else if (arg == "--sim-mode") {
            if (argc < 3 || (std::string_view(argv[2]) != "full" && std::string_view(argv[2]) != "fast"))
                throw std::invalid_argument("expected --sim-mode full|fast");
            if (mode_set) throw std::invalid_argument("duplicate --sim-mode");
            mode_set = true;
            report.fast = std::string_view(argv[2]) == "fast";
            --argc;
            ++argv;
        } else if (resident && arg == "--kv-prefix") {
            if (argc < 3 || !*argv[2]) throw std::invalid_argument("expected --kv-prefix PATH");
            report.kv_prefix = argv[2];
            --argc;
            ++argv;
        } else if (arg == "--stats-json" || arg == "--logical-macs") {
            if (argc < 3) throw std::invalid_argument("missing report option value");
            if (arg == "--stats-json") report.path = argv[2];
            else {
                const std::string_view value(argv[2]);
                const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), report.macs.emplace());
                if (ec != std::errc{} || end != value.data() + value.size())
                    throw std::invalid_argument("invalid --logical-macs");
            }
            --argc;
            ++argv;
        } else break;
        --argc;
        ++argv;
    }
    if ((report.profile || report.macs || report.fast) && report.path.empty())
        throw std::invalid_argument("use --stats-json PATH for performance options");
    return report;
}

inline bool check_fast_only(int argc, char** argv) {
    if (argc < 2 || std::string_view(argv[1]) != "--check-fast") return false;
    if (argc == 3) require_fast_compatible(read_binary_program(argv[2]));
    else if (argc == 4 && std::string_view(argv[2]) == "--package")
        require_fast_compatible(read_model_package(argv[3]));
    else throw std::invalid_argument("expected --check-fast [--package] FILE");
    std::cout << "{\"compatible\":true,\"mode\":\"fast\"}\n";
    return true;
}

class SessionReport {
    const ReportOptions& options_;
    const HostClock::time_point start_ = HostClock::now();
    HostClock::time_point prepared_{};
    HostClock::duration execution_{};
public:
    explicit SessionReport(const ReportOptions& options) : options_(options) {}

    void configure(ModelSession& session, ftlpu::C2cDmaSystem& dma,
                   std::size_t package_index = 0) {
        if (options_.path.empty()) session.enable_execution_trace();
        else {
            // The collection mode is fixed before the first load. A new
            // package resets session statistics and starts its own unit window.
            if (package_index == 0) session.enable_online_stats();
            dma.chip().start_unit_activity();
            dma.chip().enable_host_profile(options_.profile);
        }
    }

    template<class Run> void execute(Run run) {
        const auto start = HostClock::now();
        if (prepared_ == HostClock::time_point{}) prepared_ = start;
        run();
        execution_ += HostClock::now() - start;
    }

    void finish(ModelSession& session, const ftlpu::C2cDmaSystem& dma,
                const std::filesystem::path& trace) const {
        if (options_.path.empty()) session.write_execution_trace_csv(trace);
        else write_report(options_, session.stats(), session.package().executables.at(0).program.hardware,
                          dma, dma.chip().ready_activity(), false, prepared_ - start_, execution_,
                          HostClock::now() - prepared_ - execution_, {});
    }
};

} // namespace ftlpu::software::runtime::test
