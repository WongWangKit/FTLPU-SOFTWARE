#include "ftlpu/software/runtime/model_session.hpp"
#include "ftlpu/c2c/axi_profile.hpp"
#include "ftlpu/software/runtime/icu_program.hpp"
#include "ftlpu/software/runtime/macro_queue_link.hpp"
#include "ftlpu/software/runtime/weight_page_builder.hpp"

#include "ftlpu/core/bf16.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using namespace ftlpu;
using namespace ftlpu::software::runtime;

constexpr std::size_t kRows = 32;
constexpr std::size_t kWord = hw::kPhysicalVectorBytes;
constexpr bool kLegacyDistributed = kWord == 32 && hw::kLanesPerTile == 8;
constexpr std::size_t aligned_columns(std::size_t columns) {
    return ((columns + kWord - 1) / kWord) * kWord;
}
constexpr std::size_t kColumns = aligned_columns(1536);

BinaryBinding make_binding(BindingAccess access)
{
    BinaryBinding binding;
    binding.index = 0;
    binding.access = access;
    binding.element_type = BindingElementType::BF16;
    // Keep the original 32-byte distributed roundtrip on the target it fits.
    // Wider words use one planar byte pair mirrored on the two hemispheres.
    if constexpr (kLegacyDistributed) {
        binding.layout = BindingLayout::Fp16MxmDistributed16;
        binding.instruction_count = 192;
        for (std::uint16_t slice = 0; slice < 16; ++slice)
            binding.slices.push_back(slice);
    } else {
        binding.layout = BindingLayout::Fp16PairPlanar;
        binding.instruction_count = kRows * (kColumns / kWord);
        binding.slices = {0,1};
    }
    binding.byte_size = kRows * kColumns * sizeof(std::uint16_t);
    binding.base_row = 100;
    binding.address_stride = 1;
    binding.shape = {kRows, kColumns};
    binding.role = access == BindingAccess::Input ? "activation" : "result";
    binding.name = access == BindingAccess::Input ? "input" : "output";
    binding.hemisphere_mask = 3;
    binding.bank = 0;
    return binding;
}

std::vector<std::uint8_t> make_input()
{
    std::vector<std::uint8_t> result(
        kRows * kColumns * sizeof(std::uint16_t));
    for (std::size_t index = 0; index < kRows * kColumns; ++index) {
        const auto bits = Bf16::from_float(
            static_cast<float>(static_cast<int>(index % 37) - 18) / 8.0f)
                              .bits();
        result[index * 2] = static_cast<std::uint8_t>(bits);
        result[index * 2 + 1] = static_cast<std::uint8_t>(bits >> 8);
    }
    return result;
}

void test_session_target_abi()
{
    BinaryProgram program;
    program.queues.push_back({QueueKind::Mem, 0,
        {encode_icu_control_raw_word(IcuControlInstruction::Nop(3))}});
    program.max_cycle = 4;
    if (program.hardware.queue_control_version == 1) {
        program.queue_link_source.queues = program.queues;
        link_queue_controls(program, false);
    }
    ModelPackage package;
    package.model_name = "session-transport-abi";
    package.architecture = "test";
    package.executables.push_back({"identity", program, {}});
    package.invocations.push_back({"identity", 0, {}, {}, {}});
    auto system = std::make_unique<C2cDmaSystem>();
    ModelSession session(*system);
    const auto reject = [&] {
        bool rejected = false;
        try { session.load(package); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected || system->cycle() || system->ddr4().read_bytes_transferred() ||
            system->ddr4().write_bytes_transferred() || !system->can_load_program())
            throw std::runtime_error("session did not reject a foreign ABI before dispatch");
    };
    // The queue linker must not replace an incompatible target identity.
    auto& executable = package.executables.front();
    executable.program.target_abi ^= 1;
    reject();
    executable.program = program;
    // Lazy metadata and payload must agree even if both are valid in isolation.
    const auto serialize = [&](const BinaryProgram& image) {
        std::ostringstream bytes(std::ios::binary);
        write_binary_program(image, bytes);
        const auto encoded = bytes.str();
        executable.serialized_program.assign(encoded.begin(), encoded.end());
    };
    auto other = program;
    ++other.hardware.ddr_read_latency_cycles;
    other.target_abi = executable_target_abi(other.hardware);
    serialize(other);
    reject();
    serialize(program);
    session.load(std::move(package));
}

void test_planar_output(BindingElementType type, BindingLayout layout,
                       std::vector<std::uint64_t> shape,
                       std::vector<std::uint16_t> slices,
                       std::uint16_t hemisphereMask, std::int64_t baseRow,
                       const ExecutableHardwareConfig& hardware = {}, std::uint32_t stride = 1)
{
    auto inputBinding = make_binding(BindingAccess::Input);
    inputBinding.element_type = type;
    inputBinding.layout = layout;
    inputBinding.shape = shape;
    inputBinding.slices = slices;
    inputBinding.hemisphere_mask = hemisphereMask;
    inputBinding.bank = 1;
    inputBinding.base_row = baseRow;
    inputBinding.address_stride = stride;
    inputBinding.instruction_count = shape[0] * (shape[1] / hw::kPhysicalVectorBytes);
    const auto bytesPerElement = type == BindingElementType::F32 ? 4u : 2u;
    inputBinding.byte_size = shape[0] * shape[1] * bytesPerElement;
    auto outputBinding = inputBinding;
    outputBinding.access = BindingAccess::Output;
    outputBinding.name = "output";
    outputBinding.role = "result";
    BinaryProgram program;
    program.hardware = hardware;
    program.target_abi = executable_target_abi(program.hardware);
    program.bindings = {inputBinding, outputBinding};
    // Give the identity a real instruction image without moving any tensor.
    program.queues.push_back({QueueKind::Mem, 0,
        {encode_icu_control_raw_word(IcuControlInstruction::Nop(3))}});
    program.max_cycle = 4;
    ModelPackage package;
    package.model_name = "planar-output-roundtrip";
    package.architecture = "test";
    package.values = {{"input", type, shape, true, false},
                      {"output", type, shape, false, true}};
    package.executables.push_back({"identity", std::move(program), {}});
    package.invocations.push_back({"identity", 0, {{0,"input"}}, {{0,"output"}}, {}});
    std::vector<std::uint8_t> input(inputBinding.byte_size);
    for (std::size_t element = 0; element < input.size() / bytesPerElement; ++element) {
        const float value = static_cast<float>(static_cast<int>(element % 37) - 18) / 8.0f;
        if (type == BindingElementType::F32)
            std::memcpy(input.data() + element * 4, &value, 4);
        else {
            const auto bits = Bf16::from_float(value).bits();
            std::memcpy(input.data() + element * 2, &bits, 2);
        }
    }
    auto system = std::make_unique<C2cDmaSystem>();
    ModelSession session(*system);
    constexpr std::uint64_t dataBase = 0x100000000ULL;
    session.enable_online_stats();
    session.load(std::move(package), dataBase);
    session.set_input("input", input);
    const auto beginCycle = system->cycle();
    session.run();
    if (session.value("output") != input)
        throw std::runtime_error("multi-lane planar C2C output changed bytes");
    const auto& stats = session.stats();
    if constexpr (AxiProfile::distributed) {
        const auto& load = system->program_loader().statistics();
        if (stats.instruction_load_count != 1 || !load.first_ddr_request ||
            !load.all_images_committed || !load.frontend_ready || !load.program_start ||
            !load.request_accepted || !load.kernel_done_cycle || !load.dma_bytes ||
            load.images.empty() || load.images.front().image.source_address < dataBase + input.size() ||
            stats.instruction_dma_bytes != load.dma_bytes ||
            stats.instruction_load_cycles != *load.all_images_committed - *load.request_accepted ||
            stats.instruction_prime_cycles != *load.frontend_ready - *load.all_images_committed ||
            stats.instruction_startup_cycles != *load.program_start - *load.request_accepted ||
            stats.instruction_startup_cycles + stats.main_logical_cycles != stats.main_physical_cycles ||
            stats.weight_page_runtime_wait_cycles)
            throw std::runtime_error("timed session load overlapped data or lost physical cycles");
    } else if (stats.instruction_load_count || stats.instruction_dma_bytes ||
               stats.instruction_load_cycles || stats.instruction_startup_cycles) {
        throw std::runtime_error("direct session incorrectly charged timed instruction loading");
    }
    const auto elapsed = system->cycle() - beginCycle;
    if (stats.c2c_ingress_cycles + stats.main_physical_cycles + stats.c2c_egress_cycles != elapsed)
        throw std::runtime_error("planar invocation elapsed cycles do not match its physical intervals");
    if (stats.online.end != elapsed || stats.online.total_cycles() != elapsed - stats.c2c_egress_cycles ||
        stats.online.net_cycles() != stats.main_physical_cycles || stats.online.retained_cycles)
        throw std::runtime_error("online stats charged diagnostic output to the device window");
    if (session.stats().c2c_ingress_cycles + session.stats().c2c_egress_cycles > elapsed)
        throw std::runtime_error("C2C I/O accounting added absolute clocks instead of elapsed cycles");
    session.bind_recurrent_io("input","output");
    session.run();
    std::vector<std::uint8_t> zero(input.size(),0);
    session.set_input("input",zero);
    for (int step=0;step<2;++step) {
        session.run();
        const auto& current = session.stats();
        if (current.online.launches != 1 || current.online.ready != current.online.end ||
            !current.online.retained_cycles || current.online.retained_cycles != current.c2c_egress_cycles)
            throw std::runtime_error("online stats missed retained DDR state or counted a previous run");
        if (session.ddr_input_segments().empty() || session.value("output")!=input)
            throw std::runtime_error("recurrent DMA did not preserve the previous step");
    }
    session.reset_states();
    session.run();
    if (!session.ddr_input_segments().empty() || session.value("output")!=zero)
        throw std::runtime_error("recurrent reset retained a stale DDR version");
}

// A segmented FP32 recurrent state and a BF16 history share one
// transaction. Reverse the state halves to make stale versions visible.
void test_segmented_recurrent_io()
{
    const std::uint64_t w = hw::kPhysicalVectorBytes;
    auto left = make_binding(BindingAccess::Input);
    left.name = "left";
    left.layout = BindingLayout::Fp32QuadPlanar;
    left.element_type = BindingElementType::F32;
    left.shape = {1,w};
    left.slices = {0,1,2,3};
    left.byte_size = 4*w;
    left.instruction_count = 1;
    left.hemisphere_mask = 1;
    auto right = left;
    right.name = "right";
    right.index = 1;
    right.base_row++;
    auto history = left;
    history.index = 2;
    history.name = "history";
    history.layout = BindingLayout::Fp16PairPlanar;
    history.element_type = BindingElementType::BF16;
    history.byte_size = 2*w;
    history.slices = {4,5};
    auto output = [](BinaryBinding b, unsigned index, const char* name) {
        b.index = index;
        b.access = BindingAccess::Output;
        b.role = "result";
        b.name = name;
        return b;
    };
    auto state = output(left,0,"state");
    state.shape = {2,w};
    state.byte_size *= 2;
    state.instruction_count = 2;
    state.pieces = {output(right,0,"second"),output(left,0,"first")};
    auto saved = output(history,1,"saved");
    BinaryProgram program;
    program.hardware.ddr_peak_bandwidth_mbytes_per_second = 51200;
    program.bindings = {left,right,history,state,saved};
    ModelPackage package;
    package.model_name = "two-recurrent-outputs";
    package.architecture = "test";
    for (const auto& b : program.bindings)
        package.values.push_back({b.name,b.element_type,b.shape,b.access==BindingAccess::Input,
                                  b.access==BindingAccess::Output});
    package.executables.push_back({"step",program,{}});
    package.invocations.push_back({"step",0,{{0,"left"},{1,"right"},{2,"history"}},
                                             {{0,"state"},{1,"saved"}},{}});
    auto system = std::make_unique<C2cDmaSystem>();
    ModelSession session(*system);
    session.load(package);
    auto bind = [&](ModelSession& s) {
        const std::vector<std::string> halves{"left","right"};
        s.bind_recurrent_io(halves,"state");
        s.bind_recurrent_io("history","saved");
    };
    for (const std::vector<std::string> bad : {std::vector<std::string>{"left"},
            {"left","left"}, {"left","history"}, {"left","right","history"}}) {
        try { session.bind_recurrent_io(bad,"state"); }
        catch (const std::invalid_argument&) { continue; }
        throw std::logic_error("invalid state partition accepted");
    }
    bind(session);
    std::vector<std::uint8_t> a(left.byte_size,1), b(left.byte_size,2), h(history.byte_size,3);
    auto ab = a, ba = b;
    ab.insert(ab.end(),b.begin(),b.end());
    ba.insert(ba.end(),a.begin(),a.end());
    session.set_input("left",a);
    session.set_input("right",b);
    session.set_input("history",h);
    session.run();
    if (session.value("state") != ba || session.value("saved") != h)
        throw std::logic_error("initial state differs");
    const auto previous = session.stored_output("state");
    const auto historyVersion = session.stored_output("saved");
    // The second DDR output is non-finite in the initial request below.
    // Validation fails after the first output has already been stored.
    auto otherSystem = std::make_unique<C2cDmaSystem>();
    ModelSession other(*otherSystem);
    other.load(std::move(package));
    bind(other);
    other.set_input("left",b);
    other.set_input("right",a);
    other.set_input("history",std::vector<std::uint8_t>(h.size(),255));
    bool failed = false;
    try { other.run(); }
    catch (const std::logic_error& e) {
        if (std::string_view(e.what()).find("non-finite") == std::string_view::npos) throw;
        failed = true;
    }
    if (!failed) throw std::logic_error("expected invalid second output");
    for (const auto* key : {"state","saved"}) {
        try { (void)other.stored_output(key); }
        catch (const std::logic_error&) { continue; }
        throw std::logic_error("partial state visible after failed step");
    }
    const std::vector<std::uint8_t> fresh(h.size(),4);
    other.set_input("history",fresh);
    other.run();
    if (!other.ddr_input_segments().empty() || other.value("state") != ab ||
        other.value("saved") != fresh || session.stored_output("state") != previous ||
        session.stored_output("saved") != historyVersion)
        throw std::logic_error("retry or request isolation failed");
    session.set_input("history",fresh);
    for (const auto* expected : {&ab,&ba}) {
        session.run();
        if (session.ddr_input_segments().empty() || session.value("state") != *expected ||
            session.value("saved") != h)
            throw std::logic_error("incorrect recurrent version");
    }
    session.reset_states();
    session.run();
    if (!session.ddr_input_segments().empty() || session.value("saved") != fresh ||
        session.value("state") != ba)
        throw std::logic_error("reset did not discard both recurrent outputs");
}

void test_mixed_bank_output_pieces()
{
    constexpr std::size_t rowBytes = 2 * kWord;
    auto left = make_binding(BindingAccess::Input);
    left.layout = BindingLayout::Fp16PairPlanar;
    left.shape = {2,kWord};
    left.byte_size = 2 * rowBytes;
    left.instruction_count = 2;
    left.slices = {32,33};
    left.hemisphere_mask = 2;
    auto right = left;
    right.index = 1;
    right.bank = 1; // Same slice/address, distinct physical bank and payload.
    right.name = "right";
    auto output = left;
    output.access = BindingAccess::Output;
    output.shape = {4,kWord};
    output.byte_size = 4 * rowBytes;
    output.name = "output";
    output.role = "result";
    for (int row = 0; row < 2; ++row) {
        for (auto piece : {left, right}) {
            piece.access = BindingAccess::Output;
            piece.shape = {1,kWord};
            piece.byte_size = rowBytes;
            piece.instruction_count = 1;
            piece.base_row += row;
            output.pieces.push_back(std::move(piece));
        }
    }
    BinaryProgram program;
    program.hardware.ddr_peak_bandwidth_mbytes_per_second = 51200;
    program.bindings = {left,right,output};
    program.queues.push_back({QueueKind::Mem, 0,
        {encode_icu_control_raw_word(IcuControlInstruction::Nop(3))}});
    program.max_cycle = 4;
    validate_native_output_pieces(output,program.hardware);
    auto alias = output;
    alias.pieces[1].bank = 0;
    bool rejected = false;
    try { validate_native_output_pieces(alias,program.hardware); }
    catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("same-bank output alias was accepted");
    ModelPackage package;
    package.model_name = "mixed-bank-output-roundtrip";
    package.architecture = "test";
    package.values = {{"left",BindingElementType::BF16,{2,kWord},true,false},
                      {"right",BindingElementType::BF16,{2,kWord},true,false},
                      {"output",BindingElementType::BF16,{4,kWord},false,true}};
    package.executables.push_back({"identity",program,{}});
    package.invocations.push_back({"identity",0,{{0,"left"},{1,"right"}},{{0,"output"}},{}});
    std::vector<std::uint8_t> a(left.byte_size),b(right.byte_size),expected;
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = static_cast<std::uint8_t>(i);
        b[i] = static_cast<std::uint8_t>(255 - i);
    }
    for (std::size_t offset = 0; offset < a.size(); offset += rowBytes) {
        expected.insert(expected.end(),a.begin()+offset,a.begin()+offset+rowBytes);
        expected.insert(expected.end(),b.begin()+offset,b.begin()+offset+rowBytes);
    }
    auto system = std::make_unique<C2cDmaSystem>();
    ModelSession session(*system);
    session.load(package);
    session.retain_output_in_ddr("output");
    session.set_input("left",a);
    session.set_input("right",b);
    session.run();
    if (session.value("output") != expected || session.stats().c2c_egress_cycles == 0)
        throw std::runtime_error("mixed-bank output did not read both physical banks through C2C");

    // Source pieces alternate banks. Rebind two complete, adjacent logical
    // row ranges and verify both calls use the same physical DDR device.
    const auto state = session.stored_output("output");
    if constexpr (AxiProfile::distributed) {
        // Both inputs already exist below the free range. A new instruction
        // image cannot fit in the last aligned word. The valid consumer below
        // must still be able to read the original committed data.
        ModelSession overflow(*system);
        overflow.load(package, UINT64_MAX - (hw::kPhysicalVectorBytes - 1));
        overflow.bind_ddr_input("left", state, 0);
        overflow.bind_ddr_input("right", state, a.size());
        bool rejectedImage = false;
        try { overflow.run(); }
        catch (const std::overflow_error&) { rejectedImage = true; }
        if (!rejectedImage || !system->can_load_program())
            throw std::runtime_error("overflowing instruction image did not leave the system idle");
    }
    ModelSession consumer(*system);
    consumer.load(package);
    bool rejectedUnreserved = false;
    try { consumer.bind_ddr_input("left", state, 0); }
    catch (const std::invalid_argument&) { rejectedUnreserved = true; }
    if (!rejectedUnreserved)
        throw std::runtime_error("accepted a DDR snapshot overlapping session allocations");
    consumer.load(std::move(package), session.first_free_ddr_address());
    consumer.bind_ddr_input("left", state, 0);
    consumer.bind_ddr_input("right", state, a.size());
    consumer.run();
    auto secondExpected = a;
    secondExpected.insert(secondExpected.end(), b.begin(), b.end());
    if (consumer.value("output") != secondExpected || consumer.stats().host_uploads != 0 ||
        consumer.stats().c2c_ingress_bytes != secondExpected.size())
        throw std::runtime_error("stored DDR pieces did not reach their consumer through DMA");
}

void test_coalesced_output_piece_readback()
{
    constexpr std::size_t columns = 4 * kWord;
    constexpr std::size_t rowBytes = 2 * columns;
    auto input=make_binding(BindingAccess::Input);
    input.layout=BindingLayout::Fp16PairPlanar;
    input.shape={8,columns};input.byte_size=8*rowBytes;
    input.slices={32,33};input.base_row=0;
    input.instruction_count=32;input.hemisphere_mask=2;
    auto output=input;
    output.access=BindingAccess::Output;output.name="output";output.role="result";
    for(int token=7;token>=0;--token) {
        auto piece=input;
        piece.access=BindingAccess::Output;piece.shape={1,columns};piece.byte_size=rowBytes;
        piece.instruction_count=4;piece.base_row=token;piece.address_stride=8;
        output.pieces.push_back(std::move(piece));
    }
    BinaryProgram program;
    program.hardware.ddr_peak_bandwidth_mbytes_per_second=51200;
    program.bindings={input,output};
    ModelPackage package;
    package.model_name="coalesced-native-output-roundtrip";package.architecture="test";
    package.values={{"input",BindingElementType::BF16,{8,columns},true,false},
                    {"output",BindingElementType::BF16,{8,columns},false,true}};
    package.executables.push_back({"identity",program,{}});
    package.invocations.push_back({"identity",0,{{0,"input"}},{{0,"output"}},{}});
    std::vector<std::uint8_t> bytes(input.byte_size),expected;
    for(std::size_t i=0;i<bytes.size();++i)bytes[i]=(i*23+i/67)%251;
    for(int token=7;token>=0;--token)
        expected.insert(expected.end(),bytes.begin()+token*rowBytes,bytes.begin()+(token+1)*rowBytes);
    auto system=std::make_unique<C2cDmaSystem>();
    ModelSession session(*system);
    session.load(std::move(package));session.set_input("input",bytes);session.run();
    if(session.value("output")!=expected || session.stats().c2c_egress_cycles==0)
        throw std::runtime_error("coalesced C2C reads changed logical piece order");
}

} // namespace

int main(int argc, char** argv)
try {
    if (argc == 2 && std::string_view(argv[1]) == "--dual-state") {
        test_segmented_recurrent_io();
        return 0;
    }
    test_session_target_abi();
    if (argc == 2 && std::string_view(argv[1]) == "--high-bandwidth") {
        // Long bursts and non-contiguous rows on the same ICU exercise TX
        // backpressure and batching separately. Every byte traverses DDR.
        ExecutableHardwareConfig hardware;
        // The detailed AXI target has a fixed 500 MHz LPU clock.
        hardware.lpu_clock_mhz = AxiProfile::distributed ? 500 : 1000;
        hardware.ddr_peak_bandwidth_mbytes_per_second = 1200000;
        hardware.ddr_scheduling_efficiency_percent = 100;
        hardware.ddr_write_latency_cycles = 100;
        for (const auto stride : {1u, 2u})
            test_planar_output(BindingElementType::F32, BindingLayout::Fp32QuadPlanar,
                {64, hw::kPhysicalVectorBytes}, {0,1,2,3}, 2, 0, hardware, stride);
        return 0;
    }
    BinaryProgram program;
    program.hardware.ddr_peak_bandwidth_mbytes_per_second = 51200;
    program.bindings = {
        make_binding(BindingAccess::Input),
        make_binding(BindingAccess::Output),
    };

    ModelPackage package;
    package.model_name = "c2c-io-roundtrip";
    package.architecture = "test";
    package.values = {
        {"input", BindingElementType::BF16, {kRows, kColumns}, true, false},
        {"output", BindingElementType::BF16, {kRows, kColumns}, false, true},
    };
    package.executables.push_back({"identity", std::move(program), {}});
    package.invocations.push_back(
        {"identity", 0, {{0, "input"}}, {{0, "output"}}, {}});

    auto system = std::make_unique<C2cDmaSystem>();
    ModelSession session(*system);
    session.set_ddr_peak_bandwidth_mbytes_per_second(25600);
    if constexpr (AxiProfile::distributed) {
        bool rejected = false;
        try { session.load(package, 1); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) throw std::runtime_error("misaligned DDR session base accepted");
    }
    session.load(std::move(package));
    if (AxiProfile::distributed &&
        system->ddr4().config().transfer_channels != Ddr4Config{}.transfer_channels)
        throw std::runtime_error("session replaced the shared AXI service width with the D lane count");
    if (system->ddr4().config().peak_bandwidth_bytes_per_second
        != 25'600'000'000ULL)
        throw std::runtime_error(
            "ModelSession did not apply the runtime DDR bandwidth");
    const auto input = make_input();
    session.set_input("input", input);
    session.run();

    if (session.value("output") != input)
        throw std::runtime_error(
            "C2C input/output roundtrip changed the logical tensor");
    const auto& stats = session.stats();
    if (stats.host_uploads != 1 || stats.host_downloads != 1
        || stats.c2c_ingress_bytes == 0 || stats.c2c_ingress_cycles == 0
        || stats.c2c_egress_bytes == 0 || stats.c2c_egress_cycles == 0)
        throw std::runtime_error(
            "ModelSession did not account for physical C2C I/O");

    constexpr std::size_t columns = aligned_columns(1024);
    constexpr std::size_t occupied = kRows * (columns / kWord);
    static_assert(occupied <= hw::kSramDepthRows);
    constexpr auto base = hw::kSramDepthRows - occupied;
    test_planar_output(BindingElementType::BF16, BindingLayout::Fp16PairPlanar,
                       {kRows,columns}, {32,33}, 2, base < 6432 ? base : 6432);
    // Four full words per token exercise strided packing up to the bank limit.
    test_planar_output(BindingElementType::F32, BindingLayout::Fp32QuadPlanar,
                       {hw::kSramDepthRows / 4,4 * kWord}, {8,9,10,11}, 1, 0);
    test_mixed_bank_output_pieces();
    test_coalesced_output_piece_readback();
    std::cout << "model_session_c2c_io_test passed"
              << " ingress_bytes=" << stats.c2c_ingress_bytes
              << " ingress_cycles=" << stats.c2c_ingress_cycles
              << " egress_bytes=" << stats.c2c_egress_bytes
              << " egress_cycles=" << stats.c2c_egress_cycles << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << "model_session_c2c_io_test failed: "
              << error.what() << '\n';
    return 1;
}
