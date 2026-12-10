#pragma once

#include "ftlpu/compiler/Target/command_binary.hpp"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"

#include <algorithm>
#include <filesystem>

namespace ftlpu::compiler::image {

// Build one reusable ICU image for a spatial tile. Binding rows are 8-byte
// vectors, with one slice per byte plane to preserve independent MEM ports.
class Kernel {
public:
    Kernel(mlir::MLIRContext* context, const target::LPUTargetModel& target)
        : b(context), loc(b.getUnknownLoc()), module(mlir::ModuleOp::create(loc)) {
        (*module)->setAttr("ftlpu.target", target.to_attribute(context));
        (*module)->setAttr("ftlpu.icu_compression", s("raw-macro"));
        b.setInsertionPointToEnd(module->getBody());
        auto fn = b.create<mlir::func::FuncOp>(loc, "main", b.getFunctionType({}, {}));
        b.setInsertionPointToStart(fn.addEntryBlock());
    }

    void gemm(int rows, int ks, int ns) {
        for (int sl = 0; sl < 16; ++sl) bind(sl, "weight", ks * ns, sl, 0);
        for (int p = 0; p < 2; ++p) bind(16+p, "activation", ks*rows, p, 1);
        for (int p = 0; p < 4; ++p) bind(p, "result", ns*rows, 4+p, 1);
        int cycle = 12;
        for (int n = 0; n < ns; ++n) {
            for (int base = 0; base < rows; base += 32) {
                const int count = std::min(32, rows-base);
                for (int k = 0; k < ks; ++k) {
                    for (int sl = 0; sl < 16; ++sl)
                        mem(false, sl, 0, cycle-(6-sl/4), n*ks+k, sl, 1);
                    mxm("iw", cycle, 1, 0, false);
                    const int compute = cycle + 3;
                    for (int p = 0; p < 2; ++p)
                        mem(false, p, 1, compute-6, k*rows+base, 16+p, count);
                    const bool last = k+1 == ks;
                    for (int offset = 0; offset < count; offset += 8)
                        mxm("compute", compute+offset, std::min(8,count-offset), offset, last);
                    if (last)
                        for (int p = 0; p < 4; ++p)
                            mem(true, 4+p, 1, compute+5, n*rows+base, 32+p, count);
                    cycle = compute + count + 6;
                }
            }
        }
    }

    void vector(llvm::StringRef opcode, int rows) {
        const int issue = 20;
        // The shared VXM configuration also consumes the mirrored input
        // groups at SR16..23. Both groups are fed from the east hemisphere.
        for (int sl = 0; sl < 16; ++sl) {
            bind(sl, "activation", rows, sl, 0);
            mem(false, sl, 0, issue-1-sl/4, 0, 32+sl+(sl>=8 ? 8 : 0), rows);
        }
        for (int p = 0; p < 4; ++p) {
            bind(p, "result", rows, 8+p, 1);
            mem(true, 8+p, 1, issue+4+(opcode=="multiply" ? 1 : 0), 0, p, rows);
        }
        for (int q = 0; q < 2; ++q) {
            const auto zero = b.getF32FloatAttr(0);
            emit("vxm", {a("queue",i(q)), a("chain_depth",i(2)), a("cycle",i(issue-1)),
                a("opcode",s(q ? "bypass" : opcode)), a("lhs_kind",s(q ? "previous" : "stream_f32")),
                a("lhs_index",i(q ? 0 : 32)), a("lhs_immediate",zero),
                a("rhs_kind",s(q ? "immediate" : "stream_f32")), a("rhs_index",i(q ? 0 : 36)),
                a("rhs_immediate",zero), a("cast_target",s("fp32")), a("output_stream",i(q ? 0 : -1)),
                a("repeat_count",i(rows)), a("repeat_interval",i(1)), a("input_hemisphere",s("east")),
                a("output_hemisphere",s("east"))});
        }
    }

    void write(const std::filesystem::path& path) {
        b.create<mlir::func::ReturnOp>(loc);
        if (mlir::failed(mlir::verify(*module))) throw std::runtime_error("invalid generated MINI Command IR");
        auto program = target::translate_command_module(*module);
        software::runtime::write_binary_program(program, path);
    }

private:
    mlir::OpBuilder b;
    mlir::Location loc;
    mlir::OwningOpRef<mlir::ModuleOp> module;
    mlir::NamedAttribute a(llvm::StringRef name, mlir::Attribute value) { return b.getNamedAttr(name, value); }
    mlir::IntegerAttr i(int64_t n) { return b.getI64IntegerAttr(n); }
    mlir::StringAttr s(llvm::StringRef v) { return b.getStringAttr(v); }
    void emit(llvm::StringRef name, std::initializer_list<mlir::NamedAttribute> attrs) {
        mlir::OperationState state(loc, ("ftlpu.command."+name).str());
        state.addAttributes(attrs);
        b.create(state);
    }
    void bind(int index, llvm::StringRef role, int rows, int sl, int bank) {
        auto placement = b.getDictionaryAttr({a("kind",s("vector")), a("hemisphere",s("east")),
            a("bank",i(bank)), a("slices",b.getArrayAttr({i(sl)})), a("base_row",i(0)),
            a("address_stride",i(1)), a("instruction_count",i(rows))});
        emit("binding", {a("index",i(index)), a("access",s(role == "result" ? "output" : "input")),
            a("role",s(role)), a("name",s(role.str()+std::to_string(index))), a("ready_cycle",i(0)),
            a("initializer",s("none")), a("initializer_config",b.getDictionaryAttr({})),
            a("shape",b.getArrayAttr({i(rows),i(8)})), a("element_type",s("i8")),
            a("bytes",i(rows*8)), a("placement",placement)});
    }
    void mem(bool write, int sl, int bank, int cycle, int address, int stream, int rows) {
        emit("mem", {a("cycle",i(cycle)), a("queue",i(sl*2+bank)), a("opcode",s(write ? "write" : "read")),
            a("address",i(address)), a("packed_stream",i(stream)), a("repeat_count",i(rows)),
            a("repeat_interval",i(1)), a("address_stride",i(1))});
    }
    void mxm(llvm::StringRef op,int cycle,int rows,int address,bool emitResult) {
        emit("mxm", {a("opcode",s(op)), a("queue",i(0)), a("cycle",i(cycle)), a("weight_buffer",i(0)),
            a("weight_column",i(0)), a("activation_stream_base",i(16)), a("output_stream_base",i(0)),
            a("repeat_count",i(rows)), a("repeat_interval",i(1)), a("accumulator_address",i(address)),
            a("accumulator_row_stride",i(1)), a("accumulator_clear",b.getBoolAttr(emitResult)),
            a("accumulator_destination",s(emitResult ? "stream" : "sram")), a("data_format",s("bf16"))});
    }
};
} // namespace ftlpu::compiler::image
