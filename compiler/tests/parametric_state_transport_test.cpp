#include "ftlpu/compiler/Dialect/Command/IR/command_dialect.hpp"
#include "ftlpu/compiler/Target/command_binary.hpp"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "ftlpu/software/runtime/icu_program.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Parser/Parser.h"

#include <iostream>
#include <set>
#include <stdexcept>

int main() try {
    using namespace ftlpu::compiler;
    using namespace ftlpu::software::runtime;
    mlir::DialectRegistry registry;
    registry.insert<mlir::func::FuncDialect, command::CommandDialect>();
    mlir::MLIRContext context(registry);
    context.loadAllAvailableDialects();
    const char* source = R"mlir(
module {
  func.func @main() {
    ftlpu.command.mem {cycle = 0 : i64, queue = 0 : i64, opcode = "read",
      address = 0 : i64, packed_stream = 0 : i64, repeat_count = 1 : i64,
      repeat_interval = 1 : i64, address_stride = 1 : i64}
    ftlpu.command.binding {access = "internal", bytes = 32768 : i64,
      element_type = "bf16", index = 65536 : i64, initializer = "none",
      initializer_config = {}, name = "key_cache", ready_cycle = 0 : i64,
      role = "state.kv.key", shape = [64, 2, 128],
      placement = {address_stride = 1 : i64, bank = 1 : i64,
        base_row = 256 : i64, hemisphere = "both", instruction_count = 256 : i64,
        kind = "fp16_head_planar", slices = [16, 17, 18, 19]}}
    return
  }
})mlir";
    for (int64_t count : {40, 48, 52, 64}) {
        std::string error;
        const auto configured = target::LPUTargetModel::from_json(
            "{\"memory\":{\"automatic_layout\":true,\"dedicated_slice_roles\":1,"
            "\"slices_per_hemisphere\":" + std::to_string(count) + "}}", error);
        if (mlir::failed(configured)) throw std::logic_error(error);
        auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
        if (!module) throw std::logic_error("cannot parse state fixture");
        module->getOperation()->setAttr("ftlpu.target", configured->to_attribute(&context));
        module->getOperation()->setAttr("ftlpu.command_lowering", mlir::StringAttr::get(&context, "direct"));
        module->getOperation()->setAttr("ftlpu.icu_compression", mlir::StringAttr::get(&context, "raw-macro"));
        const auto binary = target::translate_command_module(*module);
        std::set<std::size_t> actual, expected;
        for (const auto& relocation : binary.address_relocations) {
            if (relocation.binding_index != 65536 || relocation.binding_access != BindingAccess::Internal)
                continue;
            const auto& queues = relocation.transport_queue ? binary.transport_queues : binary.queues;
            for (const auto& queue : queues) {
                if (queue.kind != QueueKind::Mem || queue.index != relocation.queue_index) continue;
                if (relocation.command_index >= queue.commands.size()
                    || !is_mem_synchronized_raw_packet_header(queue.commands[relocation.command_index]))
                    throw std::logic_error("state relocation does not name READ_SYNC");
                const auto packet = decode_mem_synchronized_icu_packet(queue, relocation.command_index);
                if (((packet[0].lanes[0] >> 2) & 0xffffU) + 1 != 256)
                    throw std::logic_error("READ_SYNC lost the complete state row domain");
                if (!actual.insert(queue.index).second)
                    throw std::logic_error("duplicate state read queue");
            }
        }
        for (std::size_t hemisphere = 0; hemisphere != 2; ++hemisphere)
            for (std::size_t slice = 16; slice != 20; ++slice)
                expected.insert((hemisphere * count + slice) * 2 + 1);
        if (actual != expected)
            throw std::logic_error("READ_SYNC uses host-build MEM geometry instead of executable target");
    }
    std::cout << "parametric_state_transport_test passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "parametric_state_transport_test failed: " << error.what() << '\n';
    return 1;
}
