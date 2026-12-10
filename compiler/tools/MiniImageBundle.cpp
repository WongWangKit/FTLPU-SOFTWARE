#include "MiniImageKernels.hpp"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/FileSystem.h"
#include <fstream>
#include <set>

namespace ftlpu::compiler::image {
namespace {
using namespace mlir;
namespace json = llvm::json;
using Shape = llvm::ArrayRef<int64_t>;

json::Array array(Shape shape) {
    json::Array out;
    for (auto d : shape) out.push_back(d);
    return out;
}

RankedTensorType tensor(Value v) {
    auto t = dyn_cast<RankedTensorType>(v.getType());
    if (!t || !t.hasStaticShape() || !t.getElementType().isF32() || t.getNumElements() <= 0)
        throw std::runtime_error("MINI image compilation requires nonempty static FP32 tensors");
    return t;
}

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
}

// The manifest contains the static dispatch order, tile counts, DDR layout
// operations and relocatable ICU images. Only a tile is bound to MEM at once.
static void writeBundle(mlir::ModuleOp module, const target::LPUTargetModel& target,
                   const std::filesystem::path& directory) {
    using namespace mlir;
    require(target.name() == "ftlpu-lpu-mini" && target.memory().hemispheres == 1 &&
            target.memory().banks_per_slice == 2 && target.memory().slices_per_hemisphere == 16 &&
            target.memory().sram_depth_rows == 16384 && target.throughput().mxm_rows == 8 &&
            target.throughput().mxm_columns == 8, "unsupported MINI image target geometry");
    auto fn = module.lookupSymbol<func::FuncOp>("main");
    require(fn && fn.getBody().hasOneBlock() && fn.getNumResults() == 1 &&
        llvm::hasSingleElement(module.getOps<func::FuncOp>()), "expected a single static main function");
    llvm::DenseMap<Value, int64_t> ids;
    llvm::DenseMap<Value, double> splats;
    std::set<std::string> kernels;
    json::Array nodes;
    const auto append = [&](Value v, json::Object node) {
        ids[v] = nodes.size();
        node["shape"] = array(tensor(v).getShape());
        nodes.push_back(std::move(node));
    };
    for (auto v : fn.getArguments())
        append(v, json::Object{{"op","input"},{"index",static_cast<int64_t>(v.getArgNumber())}});

    for (auto& op : fn.front().without_terminator()) {
        require(op.getNumResults()==1, "expected single-result StableHLO operations");
        auto v = op.getResult(0);
        auto t = tensor(v);
        json::Object node;
        json::Array args;
        for (auto operand : op.getOperands()) args.push_back(ids.at(operand));
        node["args"] = std::move(args);
        if (auto c = dyn_cast<stablehlo::ConstantOp>(op)) {
            auto data = dyn_cast<DenseFPElementsAttr>(c.getValue());
            require(bool(data), "expected dense float constant");
            node["op"] = "constant";
            if (data.isSplat()) {
                splats[v] = data.getSplatValue<llvm::APFloat>().convertToDouble();
                node["splat"] = splats[v];
            } else {
                std::string file = "c" + std::to_string(nodes.size()) + ".f32";
                std::ofstream out(directory/file, std::ios::binary);
                auto raw = data.getRawData();
                out.write(raw.data(), raw.size());
                out.close();
                require(bool(out), "failed to write model parameter");
                node["file"] = file;
            }
        } else if (mlir::isa<stablehlo::ReshapeOp>(op)) {
            node["op"] = "reshape";
        } else if (auto b = dyn_cast<stablehlo::BroadcastInDimOp>(op)) {
            node["op"] = "broadcast";
            node["dims"] = array(b.getBroadcastDimensions());
            if (splats.contains(b.getOperand())) splats[v] = splats.at(b.getOperand());
        } else if (auto p = dyn_cast<stablehlo::TransposeOp>(op)) {
            node["op"] = "transpose";
            node["dims"] = array(p.getPermutation());
        } else if (auto c = dyn_cast<stablehlo::ConcatenateOp>(op)) {
            node["op"] = "concatenate";
            node["axis"] = static_cast<int64_t>(c.getDimension());
        } else if (auto conv = dyn_cast<stablehlo::ConvolutionOp>(op)) {
            auto dims = conv.getDimensionNumbers();
            const int64_t spatial[] = {2, 3};
            require(dims.getInputBatchDimension()==0 && dims.getInputFeatureDimension()==1 &&
                dims.getKernelOutputFeatureDimension()==0 && dims.getKernelInputFeatureDimension()==1 &&
                dims.getOutputBatchDimension()==0 && dims.getOutputFeatureDimension()==1 &&
                dims.getInputSpatialDimensions()==Shape(spatial) && dims.getKernelSpatialDimensions()==Shape(spatial) &&
                dims.getOutputSpatialDimensions()==Shape(spatial) && conv.getFeatureGroupCount()==1 &&
                conv.getBatchGroupCount()==1, "MINI convolution requires NCHW/OIHW ungrouped layout");
            for (auto attr : {conv.getLhsDilation(),conv.getRhsDilation()})
                require(!attr || llvm::all_of(*attr, [](auto n){return n==1;}), "unsupported dilated convolution");
            if (auto rev=conv.getWindowReversal())
                require(llvm::none_of(*rev, [](bool n){return n;}), "unsupported reversed convolution window");
            auto w = tensor(op.getOperand(1)).getShape();
            auto out = t.getShape();
            require(out[0]==1, "MINI image convolution currently requires batch one");
            const int ks = (w[1]*w[2]*w[3]+7)/8;
            const int ns = (w[0]+7)/8;
            const int bankRows = target.memory().sram_depth_rows;
            const int rows = std::min<int>(256, (bankRows/std::max(ks,ns))/8*8);
            require(rows>0 && ks*ns<=bankRows, "weight tile exceeds bank capacity");
            const std::string file = "mxm_"+std::to_string(rows)+"_"+std::to_string(ks)+"_"+std::to_string(ns)+".ftlpu";
            if (kernels.insert(file).second) {
                Kernel k(module.getContext(), target); k.gemm(rows,ks,ns); k.write(directory/file);
            }
            node["op"]="mxm"; node["kernel"]=file; node["tile"]=rows;
            node["dispatches"]=(out[2]*out[3]+rows-1)/rows;
            const int64_t ones[]={1,1};
            node["stride"]=array(conv.getWindowStrides().value_or(Shape(ones)));
            std::vector<int64_t> pads(4,0);
            if (auto attr=conv.getPadding()) {
                auto values=attr->getValues<int64_t>();
                pads.assign(values.begin(),values.end());
            }
            require(llvm::all_of(pads, [](auto n){return n>=0;}), "unsupported negative padding");
            node["padding"]=array(pads);
        } else if (mlir::isa<stablehlo::AddOp,stablehlo::MulOp,stablehlo::MaxOp>(op)) {
            const bool add=mlir::isa<stablehlo::AddOp>(op), mul=mlir::isa<stablehlo::MulOp>(op);
            auto rhs = op.getOperand(1);
            if (splats.contains(rhs) && ((add && splats.at(rhs)==0) || (mul && splats.at(rhs)==1))) {
                ids[v] = ids.at(op.getOperand(0));
                continue;
            }
            const std::string opcode=add ? "add" : mul ? "multiply" : "max";
            const int rows=std::min<int64_t>(4096,(t.getNumElements()+7)/8);
            const auto file=opcode+"_"+std::to_string(rows)+".ftlpu";
            if (kernels.insert(file).second) {
                Kernel k(module.getContext(),target); k.vector(opcode,rows); k.write(directory/file);
            }
            node["op"]="vxm"; node["kernel"]=file; node["tile"]=rows*8;
            node["dispatches"]=(t.getNumElements()+rows*8-1)/(rows*8);
        } else {
            throw std::runtime_error("unsupported MINI image operation: "+op.getName().getStringRef().str());
        }
        append(v,std::move(node));
    }
    auto ret=cast<func::ReturnOp>(fn.front().getTerminator());
    json::Object manifest{{"format","ftlpu.mini-image.v1"},{"nodes",std::move(nodes)},
        {"output",ids.at(ret.getOperand(0))},{"target",target.name()}};
    std::ofstream out(directory/"program.json");
    out << llvm::formatv("{0:2}",json::Value(std::move(manifest))).str() << '\n';
    out.close();
    require(bool(out), "failed to write MINI image manifest");
}
void compileBundle(mlir::ModuleOp module, const target::LPUTargetModel& target,
                   const std::filesystem::path& output) {
    const auto directory = std::filesystem::absolute(output);
    require(!std::filesystem::exists(directory), "bundle output directory already exists");
    std::filesystem::create_directories(directory.parent_path());
    llvm::SmallString<256> temporary;
    if (auto error = llvm::sys::fs::createUniqueDirectory(directory.string(), temporary))
        throw std::system_error(error);
    const std::filesystem::path work(temporary.str().str());
    try {
        writeBundle(module, target, work);
        std::filesystem::rename(work, directory);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove_all(work, ignored);
        throw;
    }
}
} // namespace ftlpu::compiler::image
