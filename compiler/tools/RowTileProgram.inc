#include "ftlpu/compiler/Dialect/Plan/Analysis/projection_transfer.hpp"
#include "ftlpu/software/runtime/c2c_packet_routes.hpp"
// Called only from the compiler driver. A row program owns independent
// invocations, their typed row extents and a common set of verified images.
// Weight blocks, K reduction trees and element precision stay in Kernel IR.
namespace row_program {
namespace fs = std::filesystem;
namespace rs = ftlpu::row_stripe;
using I = std::int64_t;
using Problem = ftlpu::compiler::plan::RowTileProblem;
using Choice = ftlpu::compiler::plan::RowTileChoice;
using Work = ftlpu::compiler::plan::RowTileWork;
using Result = ftlpu::compiler::plan::RowTileResult;
using Target = ftlpu::compiler::target::LPUTargetModel;
using Shape = llvm::SmallVector<I,3>;

static void check(bool ok,const std::string &msg) {
    if (!ok) throw std::runtime_error("row program: "+msg);
}

using Json=llvm::json::Object;
using Array=llvm::json::Array;

static llvm::json::Value document(const fs::path &path) {
    auto f=llvm::MemoryBuffer::getFile(path.string());
    check(bool(f),"cannot open "+path.string());
    auto doc=llvm::json::parse((*f)->getBuffer());
    if(!doc)throw std::runtime_error(llvm::toString(doc.takeError()));
    return std::move(*doc);
}

static void record(const fs::path &path,Json object) {
    row_files::text(path,llvm::formatv("{0:2}\n",llvm::json::Value(std::move(object))).str());
}

#include "RowLaunch.inc"

struct Region {
    I m, k, h;
    std::vector<fs::path> paths;
    std::vector<Shape> shapes(I rows) const {
        return {{rows,2*h},{rows,2*h},{rows,2,h},{2,rows,h},{2,rows*h},
                {1,rows*h},{rows,h},{1,rows*h},{rows,h},{rows,h},{rows,h},
                {rows,k},{rows,k}};
    }

    // Row specialization is legal only for a closed single-result region.
    // Check the reshapes and both uses of the transposed slice explicitly:
    // even a rank-preserving view can interleave tokens.
    explicit Region(mlir::ModuleOp mod) {
        check(llvm::hasSingleElement(mod.getBody()->getOperations()),"need one closed function");
        auto f=mlir::dyn_cast<mlir::func::FuncOp>(mod.getBody()->front());
        check(f && llvm::hasSingleElement(f.getBody()) && f.getNumArguments()==3 &&
              f.getNumResults()==1,"expected a stateless packed gated projection");
        auto arg=[&](unsigned i) {
            auto t=mlir::dyn_cast<mlir::RankedTensorType>(f.getArgument(i).getType());
            check(t && t.hasStaticShape() && t.getRank()==2 && !t.getEncoding(),
                  "expected ordinary static matrices");
            return t;
        };
        auto x=arg(0), w=arg(1), d=arg(2);
        m=x.getDimSize(0); k=x.getDimSize(1); h=d.getDimSize(0);
        check(m>0 && k>0 && h>0 && m<=INT32_MAX && k<=INT32_MAX && h<=INT32_MAX &&
              x.getElementType().isBF16() && w.getElementType().isSignlessInteger(8) &&
              d.getElementType().isSignlessInteger(8) && w.getDimSize(0)==k &&
              w.getDimSize(1)==2*h && d.getDimSize(1)==k && f.getResultTypes()[0]==x,
              "expected BF16[M,K], W8[K,2H], W8[H,K] and BF16[M,K]");
        auto files=f->getAttrOfType<mlir::ArrayAttr>("ftlpu.logical_inputs");
        check(files && files.size()==3,"missing logical inputs");
        for (auto a:files) {
            auto s=mlir::dyn_cast<mlir::StringAttr>(a);
            check(s && !s.getValue().empty(),"empty logical input");
            paths.push_back(fs::canonical(s.getValue().str()));
        }
        check(fs::file_size(paths[0])==rs::byte_count(m,k) &&
              fs::file_size(paths[1])==rs::byte_count(k,2*h,1) &&
              fs::file_size(paths[2])==rs::byte_count(h,k,1),"logical input length mismatch");
        std::vector<mlir::Operation*> ops;
        for (auto &op:f.front()) ops.push_back(&op);
        check(ops.size()==14 && mlir::isa<mlir::func::ReturnOp>(ops.back()),
              "unsupported region (state, reduction or extra operations)");
        const char *names[]={"matmul","vector_alu","reshape","transpose","reshape",
            "slice_rows","reshape","slice_rows","reshape","vector_alu","vector_alu",
            "matmul","vector_alu"};
        const std::vector<std::vector<int>> inputs={{-1,-2},{0,0},{1},{2},{3},{4},{5},
            {4},{7},{8,8},{9,6},{10,-3},{11,11},{12}};
        auto types=shapes(m);
        for (unsigned i=0;i<ops.size();++i) {
            auto *op=ops[i];
            check(!op->getNumRegions() && op->getNumOperands()==inputs[i].size(),
                  "unexpected region operands");
            for (unsigned j=0;j<inputs[i].size();++j) {
                const int src=inputs[i][j];
                mlir::Value v=src<0 ? mlir::Value(f.getArgument(-src-1)) : ops[src]->getResult(0);
                check(op->getOperand(j)==v,"not an independent row data flow");
            }
            if (i==13) break;
            check(op->getName().getStringRef()==std::string("ftlpu.kernel.")+names[i]
                  && op->getNumResults()==1,"unsupported row operation");
            auto out=mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
            check(out && !out.getEncoding() && out.getShape()==llvm::ArrayRef<I>(types[i]) &&
                  ((i==0 || i==11)?out.getElementType().isF32():out.getElementType().isBF16()),
                  "unexpected intermediate shape or precision");
            if (i==1 || i==9 || i==10 || i==12) {
                auto kind=op->getAttrOfType<mlir::StringAttr>("kind");
                auto reduce=op->getAttrOfType<mlir::BoolAttr>("reduce");
                check(kind && kind.getValue()==(i==9?"silu":i==10?"multiply":"cast") &&
                      reduce && !reduce.getValue(),"unsupported elementwise semantics");
            }
        }
        auto perm=ops[3]->getAttrOfType<mlir::DenseI64ArrayAttr>("permutation");
        auto algorithm=ops[9]->getAttrOfType<mlir::StringAttr>("ftlpu.silu_algorithm");
        auto a=ops[5]->getAttrOfType<mlir::IntegerAttr>("offset");
        auto b=ops[7]->getAttrOfType<mlir::IntegerAttr>("offset");
        check(perm && perm.asArrayRef()==llvm::ArrayRef<I>({1,0,2}) &&
              a && a.getInt()==0 && b && b.getInt()==1 &&
              algorithm && algorithm.getValue()=="direct_sigmoid" &&
              ops[0]->hasAttrOfType<mlir::UnitAttr>("ftlpu.rhs_independent_halves") &&
              !ops[11]->hasAttr("ftlpu.rhs_independent_halves") &&
              ops[10]->hasAttrOfType<mlir::UnitAttr>("ftlpu.vector_require_fp32"),
              "unproved packed gate or rounding contract");
        for (auto i:{0,11}) {
            auto rows=ops[i]->getAttrOfType<mlir::IntegerAttr>("m");
            check(rows && rows.getInt()==m,"inconsistent projection length");
        }
    }

    void specialize(mlir::ModuleOp src,I rows,const fs::path &dir) const {
        mlir::OwningOpRef<mlir::ModuleOp> copy(src.clone());
        auto f=*copy->getOps<mlir::func::FuncOp>().begin();
        mlir::Builder b(f.getContext());
        auto input=mlir::RankedTensorType::get({rows,k},b.getBF16Type());
        f.getArgument(0).setType(input);
        f.setType(b.getFunctionType({input,f.getArgument(1).getType(),f.getArgument(2).getType()},{input}));
        auto dims=shapes(rows);
        unsigned i=0;
        for (auto &op:f.front().without_terminator()) {
            auto value=op.getResult(0);
            auto type=mlir::cast<mlir::RankedTensorType>(value.getType());
            value.setType(mlir::RankedTensorType::get(dims[i],type.getElementType()));
            if (i==0 || i==11) op.setAttr("m",b.getI64IntegerAttr(rows));
            ++i;
        }
        const auto slice=dir/"sample.bf16";
        rs::Bytes data(rs::byte_count(rows,k),0);
        std::ifstream in(paths[0],std::ios::binary);
        check(bool(in.read(data.data(),rs::byte_count(std::min(rows,m),k))),"reading sample");
        auto out=rs::create(slice);
        out.write(data.data(),data.size());
        out.close();
        f->setAttr("ftlpu.logical_inputs",b.getArrayAttr({b.getStringAttr(slice.string()),
            b.getStringAttr(paths[1].string()),b.getStringAttr(paths[2].string())}));
        f->setAttr("ftlpu.artifact_directory",b.getStringAttr(dir.string()));
        check(mlir::succeeded(mlir::verify(*copy)),"invalid specialized Kernel");
        std::error_code error;
        llvm::raw_fd_ostream os((dir/"kernel.mlir").string(),error);
        check(!error,error.message());
        copy->print(os);
        os.close();
        check(!os.has_error(),"writing specialized kernel");
    }
};

struct Trial {
    fs::path dir;
    rs::Plan plan;
    I cycles=0, slots=0, startup=0, waits=0, bytes=0, pages=0, frames=0;
    I uploadBytes=0, downloadBytes=0, download=0, txLanes=0, drainBatches=0;
    std::string error;
};

// Count transfers in vector-sized physical words. Each replica is uploaded
// independently. The last partial column also consumes a full MEM word.
static void hostTraffic(Trial &t,const ftlpu::software::runtime::BinaryProgram &program,
                        const Problem &p,const Target &target,const Args &args,
                        const std::set<std::uint32_t> &aliases={}) {
    namespace rt=ftlpu::software::runtime;
    const auto &ext=target.external_memory();
    const I encoded=rt::encodableC2cRoutes(target.streams().c2c_streams_per_direction);
    const I depth=ext.dma_fifo_depth_vectors;
    check(encoded>0 && depth>0,"missing host DMA geometry");
    // Same physical-width gate as ModelSession::download_binding_through_c2c.
    // A price override never grants more physical TX lanes.
    const auto peak=std::uint64_t(ext.ddr_peak_bandwidth_mbytes_per_second)*
                    ext.ddr_scheduling_efficiency_percent;
    t.txLanes=rt::c2cOutputLanes(encoded,peak,ext.lpu_clock_mhz,p.word);
    ftlpu::compiler::plan::RowOutputTraffic output;
    auto account=[&](const auto &b,bool input) {
        if (b.layout==rt::BindingLayout::Fp16HemispherePairPlanar ||
            b.layout==rt::BindingLayout::Fp32HemispherePairPlanar) {
            // The final word of an odd number of blocks has one owner.
            // Count the actual C2C segments with the runtime's layout
            // routine. No tensor arithmetic or duplicate last side.
            const I cap=I(target.memory().words_per_bank)*p.word*8;
            check(b.byte_size && b.byte_size<=std::uint64_t(cap) &&
                  b.hemisphere_mask==3 && target.memory().hemispheres==2,
                  "invalid paired host binding in row program");
            const std::vector<std::uint8_t> bytes(b.byte_size);
            auto image=rt::pack_binding_image(b,bytes,program.hardware);
            I words=0;
            for(const auto &segment:image.segments) {
                check(segment.hemisphere<2 && segment.vector_count,"invalid paired host segment");
                words+=segment.vector_count;
                if (!input) output.record(b.bank,segment.hemisphere,segment.slice,segment.vector_count);
            }
            check(words>0 && words*p.word==I(image.data.size()),"incomplete paired transfer");
            (input?t.uploadBytes:t.downloadBytes)+=words*p.word;
            return;
        }
        check(!b.slices.empty() && b.instruction_count>0 && b.hemisphere_mask &&
              (b.layout==rt::BindingLayout::Fp16PairPlanar ||
               b.layout==rt::BindingLayout::Fp32QuadPlanar ||
               b.layout==rt::BindingLayout::Fp32ScalarBroadcastPlanar),
              "unsupported host binding in row program (layout "+
              std::to_string(int(b.layout))+", mask "+std::to_string(int(b.hemisphere_mask))+
              ", count "+std::to_string(b.instruction_count)+")");
        const I words=b.instruction_count*I(b.slices.size());
        for (I side=0;side<target.memory().hemispheres;++side) {
            if (!(b.hemisphere_mask & (1u<<side))) continue;
            if (input) t.uploadBytes+=words*p.word;
            else {
                t.downloadBytes+=words*p.word;
                for (auto slice:b.slices) output.record(b.bank,side,slice,b.instruction_count);
            }
        }
    };
    for (const auto &binding:program.bindings) {
        if (binding.paged_weight || binding.access==rt::BindingAccess::Internal) continue;
        const bool input=binding.access==rt::BindingAccess::Input;
        if (input && aliases.count(binding.index)) continue;
        if (binding.pieces.empty()) account(binding,input);
        else for (const auto &piece:binding.pieces) account(piece,input);
    }
    check(t.uploadBytes>0 && t.downloadBytes>0,"missing physical host transfers");
    t.drainBatches=output.batches(t.txLanes,depth);
    check(t.drainBatches>0,"missing host output bursts");
    // Optional end-to-end directional bandwidths already include DMA setup,
    // synchronization, and DDR contention on a particular deployment.
    auto elapsed=[&](I bytes,I rate) {
        check(bytes<=INT64_MAX/p.clockMHz/100,"host transfer overflow");
        return rate ? Problem::ceilDiv(bytes*p.clockMHz,rate) : p.transfer(bytes);
    };
    t.startup=elapsed(t.uploadBytes,args.rowIngressMBps);
    if (!args.rowIngressMBps) t.startup+=ext.ddr_read_latency_cycles;
    t.download=elapsed(t.downloadBytes,args.rowEgressMBps);
    if (!args.rowEgressMBps) {
        const I refill=I(ext.ddr_write_latency_cycles)+target.throughput().tile_rows;
        check(refill>0 && t.drainBatches<=(INT64_MAX-t.download)/refill,"host egress cost overflow");
        t.download+=t.drainBatches*refill;
    }
}

// Both graph families use exactly the same independent Plan emission,
// replay, issue verification and native Compute accounting.
static void compileTrial(const Args &args,const fs::path &dir,
                         const fs::path &kernel,const fs::path &logical) {
    Args child=args;
    child.emitRowProgram=false;
    child.logical_inputs=logical;
    child.row={};
    child.rowManifest.clear();
    child.input=kernel;
    child.require_resolved_handoffs=true;
    child.emit_plan=true;
    child.output=dir/"plan.mlir";
    std::string rejection;
    if(compileOne(child,&rejection))
        throw std::runtime_error("Kernel to Plan rejected: "+rejection);
    child.input_plan=child.output;
    child.emit_plan=false;
    child.emitDeviceTasks=true;
    child.verify_icu_issues=true;
    child.deviceTaskInputs=dir/"inputs.txt";
    child.output=dir/"tasks.json";
    if(compileOne(child,&rejection))
        throw std::runtime_error("physical compilation rejected: "+rejection);
}

static auto readTrial(Trial &t,const Target &target) {
    namespace rt=ftlpu::software::runtime;
    auto program=rt::read_binary_program(t.dir/"task0.ftlpu");
    t.cycles=program.max_cycle+target.throughput().tile_rows;
    for (const auto &image:program.native_compute_images) {
        if (image.kind!=rt::NativeComputeImage::Kind::Mxm) continue;
        auto mxm=ftlpu::decode_mxm_program_image(image.words);
        for (const auto &run:mxm.program.runs) {
            if (run.stream!=ftlpu::MxmStream::Compute) continue;
            const auto count=std::uint64_t(run.count)*(run.per_token?mxm.rows:1u);
            check(count && run.interval && count<=std::uint64_t(INT64_MAX-t.slots),
                  "invalid native Compute extent");
            t.slots+=I(count);
        }
    }
    return program;
}

static I sumTrials(const std::map<I,Trial> &trials,const Choice &c,I Trial::*field, I tail) {
    const I a=c.calls>1 ? trials.at(c.main).*field : 0, b=trials.at(tail).*field;
    check(a>=0 && b>=0 && c.calls>=1 && (!a || c.calls-1<=(INT64_MAX-b)/a),
          "aggregate row price overflow");
    return (c.calls-1)*a+b;
}

static void score(Trial &t,const Problem &p,const Target &target,I rows,I width,const Args &args) {
    namespace rt=ftlpu::software::runtime;
    t.plan=rs::read_graph(t.dir/"graph_plan.json",rs::ColumnSchema::Typed);
    check(t.plan.rows==rows && t.plan.width==width,"row ABI mismatch");
    check(fs::exists(t.dir/"model.ftlpum") && !fs::exists(t.dir/"task1.ftlpu"),
          "only a verified single-image tile is supported");
    auto program=readTrial(t,target);
    Work{rows,t.slots,t.cycles}.validate(p);
    std::map<unsigned,I> sizes;
    for (auto &b:program.bindings)
        if (b.access==rt::BindingAccess::Input && b.paged_weight) {
            check(b.page_count==1 && b.byte_size && b.byte_size<=std::uint64_t(p.weightBytes),
                  "expected one physical weight page per binding");
            sizes.emplace(b.index,b.byte_size);
        }
    std::vector<std::pair<I,I>> stops;
    for (auto &u:program.weight_page_uses) {
        check(sizes.count(u.binding_index) && u.page_index==0 && u.ready_cycle<=program.max_cycle,
              "invalid page use");
        stops.emplace_back(u.ready_cycle,sizes.at(u.binding_index));
    }
    std::sort(stops.begin(),stops.end());
    check(!stops.empty(),"missing physical weight uses");
    // Approximate the available transfer window from consecutive consumer
    // ready times. The runtime independently proves launch and RX admission.
    I last=0;
    for (auto [ready,bytes]:stops) {
        const I service=std::max(p.transfer(bytes)+p.latency,
            ftlpu::compiler::plan::estimateProjectionTransferCycles(target,bytes));
        ftlpu::compiler::schedule::HoldPageTraffic page{ready-last,service,0,0};
        t.waits+=std::max<I>(0,page.lateness(0));
        t.bytes+=bytes;
        last=ready;
    }
    t.pages=I(stops.size());
    hostTraffic(t,program,p,target,args);
    auto tasks=llvm::MemoryBuffer::getFile((t.dir/"tasks.json").string());
    check(bool(tasks),"no task manifest");
    auto doc=llvm::json::parse((*tasks)->getBuffer());
    if (!doc) throw std::runtime_error(llvm::toString(doc.takeError()));
    const auto *jobs=doc->getAsArray();
    check(jobs && jobs->size()==1 && (*jobs)[0].getAsObject(),"invalid task list");
    t.frames=(*jobs)[0].getAsObject()->getInteger("vxm_commands").value_or(-1);
    check(t.frames>0,"missing VXM commands");
}

static I serviceRate(const Target &target,const Args &args) {
    const I w=target.memory().bytes_per_word;
    const auto &ext=target.external_memory();
    const auto &hw=target.throughput();
    check(std::max({args.rowBandwidthMBps,args.rowIngressMBps,args.rowEgressMBps})<=
          ext.ddr_peak_bandwidth_mbytes_per_second,"bandwidth exceeds physical peak");
    const auto curve=ftlpu::compiler::plan::projection_transfer::readCurve(target);
    const I sample=curve.shortBytes>0?3*curve.shortBytes:w*w*hw.mxms_per_hemisphere*target.memory().hemispheres;
    const I service=ftlpu::compiler::plan::estimateProjectionTransferCycles(target,sample);
    const I modeled=std::min<I>(ext.ddr_peak_bandwidth_mbytes_per_second*ext.ddr_scheduling_efficiency_percent/100,
                                sample*ext.lpu_clock_mhz/std::max<I>(1,service));
    return args.rowBandwidthMBps?args.rowBandwidthMBps:modeled;
}

static Problem problem(const Region &r, const Target &target, const Args &args) {
    const auto &hw=target.throughput();
    const auto &ext=target.external_memory();
    const I w=target.memory().bytes_per_word;
    check(w>0 && w%8==0 && hw.mxm_columns==w && hw.mxm_rows==w &&
          hw.tile_rows*hw.lanes_per_tile==w && hw.mxm_accumulator_blocks>=2,
          "unsupported matrix geometry");
    auto columns=Problem::ceilDiv(r.k,w), blocks=Problem::ceilDiv(r.h,w);
    check(columns<=65536 && blocks<=65536 && w<=4096,"unsupported matrix extent");
    const I tiles=3*columns*blocks;
    const auto maxRows=ftlpu::compiler::target::NativeProjectionTiming::supportsLongSweep(target,w+8)
        ? std::min<I>({2*w,1023,target.memory().words_per_bank/2}) : w;
    const I rate=serviceRate(target,args);
    return {r.m,w,8,w*hw.mxm_accumulator_blocks,2,maxRows,
        hw.mxms_per_hemisphere*target.memory().hemispheres,tiles,tiles*w*w,
        2*columns*w,2*r.k,ext.lpu_clock_mhz,
        rate,100,ext.ddr_read_latency_cycles};
}

static std::string stripeIdentity(const Region &region,const Args &args) {
    std::string id=row_files::hashFile(args.input)+row_files::hashFile(args.target_config);
    for(const auto &path:region.paths)id+=row_files::hashFile(path);
    return id;
}

static int run(mlir::ModuleOp mod,const Args &args,const Target &target) {
    check(args.input_stage==InputStage::Kernel && !args.emit_plan && !args.emitDeviceTasks &&
          args.input_plan.empty() && args.deviceTaskInputs.empty() && !args.target_config.empty() &&
          args.triton.manifest.empty() && !args.kv_cache_capacity && !args.decode_past_len &&
          !args.decode_current_len && !args.emit_operator_map,
          "use a stateless Kernel and --target-config without other output modes");
    Region r(mod);
    auto p=problem(r,target,args);
    auto choices=ftlpu::compiler::plan::rankRowTiles(p);
    auto file=fs::absolute(args.output);
    auto root=file.parent_path()/(file.filename().string()+".d");
    check(!fs::exists(file) && !fs::exists(root),"choose a new manifest path");
    fs::create_directories(root);
    std::map<I,Trial> trials;
    auto probe=[&](I rows) -> bool {
        if (auto it=trials.find(rows);it!=trials.end()) return it->second.error.empty();
        auto &t=trials[rows];
        t.dir=root/("m"+std::to_string(rows));
        check(fs::create_directory(t.dir),"cannot create trial directory");
        llvm::errs()<<"row program: verifying M="<<rows<<"\n";
        try {
            r.specialize(mod,rows,t.dir);
            compileTrial(args,t.dir,t.dir/"kernel.mlir",{});
            score(t,p,target,rows,r.k,args);
            llvm::errs()<<"row program: M="<<rows<<" verified, static cycles "<<t.cycles<<"\n";
            return true;
        } catch (const std::invalid_argument &e) {
            t.error=e.what();
            llvm::errs()<<"row program: M="<<rows<<" invalid: "<<t.error<<"\n";
            return false;
        } catch (const std::runtime_error &e) {
            t.error=e.what();
            llvm::errs()<<"row program: M="<<rows<<" ineligible: "<<t.error<<"\n";
            return false;
        }
    };

    // Always include the one-word baseline, even when it ranks poorly.
    auto base=std::find_if(choices.begin(),choices.end(),[&](auto &c){ return c.main==p.word; });
    check(base!=choices.end(),"missing one-word strategy");
    std::rotate(choices.begin(),base,base+1);
    // Probe another capacity class before spending the whole budget on
    // adjacent sizes which can all fail on the same fragmented bank.
    if (choices.size()>2 && args.rowTrials>1) {
        const auto mid=(p.word+choices[1].main)/2;
        auto it=std::find_if(choices.begin()+2,choices.end(),
                             [&](const auto &c){return c.main<=mid;});
        if (it!=choices.end()) std::rotate(choices.begin()+2,it,it+1);
    }
    llvm::json::Array ranks,variants,requests;
    Result baseline,fastest,qualified;
    int attempted=0;
    for (const Choice &c:choices) {
        llvm::json::Object item{{"main_rows",c.main},{"tail_rows",c.tail},{"calls",c.calls},
            {"tail_live",c.liveTail},{"estimated_screen_cost",c.estimated}};
        if (c.main!=p.word && attempted>=args.rowTrials) {
            item["status"]="not_probed";
        } else {
            if (c.main!=p.word) ++attempted;
            if (probe(c.main) && probe(c.tail)) {
                auto sum=[&](I Trial::*field) { return sumTrials(trials,c,field,c.tail); };
                const Work work{r.m+c.padding(),sum(&Trial::slots),sum(&Trial::cycles)};
                work.validate(p);
                const I startup=sum(&Trial::startup),wait=sum(&Trial::waits);
                const I finalDownload=trials.at(c.tail).download;
                const I internal=sum(&Trial::download)-finalDownload;
                I price=work.staticCycles;
                for (const I part:{startup,wait,internal}) {
                    check(part<=INT64_MAX-price,"aggregate row price overflow");
                    price+=part;
                }
                const Result offer{c,work,price};
                if (c.main==p.word) baseline=offer;
                const bool passes=work.preserves(p,baseline.work);
                fastest.consider(offer);
                if (passes) qualified.consider(offer);
                item["estimated_cycles"]=price;
                item["static_cycles"]=work.staticCycles;
                item["physical_rows"]=work.physicalRows;
                item["mxm_slots"]=work.computeSlots;
                item["static_net_mxm_pct"]=work.mxmPercent(p);
                item["preserves_baseline_net_mxm"]=passes;
                item["estimated_startup"]=startup;
                item["estimated_wait"]=wait;
                item["estimated_intermediate_download"]=internal;
                item["estimated_final_diagnostic"]=finalDownload;
                item["status"]="verified_static_only";
            } else item["status"]="rejected";
        }
        check(baseline.choice.calls>0,"no physically verified one-word MXM baseline");
        ranks.push_back(std::move(item));
    }
    const auto &selected=args.rowAllowNetRegression?fastest:qualified;
    const auto &best=selected.choice;
    check(best.calls>0,"no physically verified tile strategy");
    for (auto &[rows,t]:trials) {
        llvm::json::Object program{{"rows",rows},{"directory",t.dir.filename().string()}};
        if (!t.error.empty()) program["error"]=t.error;
        else {
            program["static_cycles"]=t.cycles;
            program["weight_bytes"]=t.bytes;
            program["page_uses"]=t.pages;
            program["vxm_commands"]=t.frames;
            program["estimated_wait"]=t.waits;
            program["estimated_startup"]=t.startup;
            program["estimated_download"]=t.download;
            program["available_tx_lanes"]=t.txLanes;
            program["minimum_output_batches"]=t.drainBatches;
            program["upload_bytes"]=t.uploadBytes;
            program["download_bytes"]=t.downloadBytes;
            program["mxm_slots"]=t.slots;
            program["static_net_mxm_pct"]=Work{rows,t.slots,t.cycles}.mxmPercent(p);
        }
        variants.push_back(std::move(program));
    }
    const auto prefix=(best.calls-1)*best.main;
    if (prefix) {
        const auto &main=trials.at(best.main);
        rs::pack(rs::Matrix(main.plan,prefix,r.k),main.dir/"inputs.txt",r.paths[0],root,
                 0,best.calls-1,0,r.m,0);
    }
    const auto &tail=trials.at(best.tail);
    rs::pack(rs::Matrix(tail.plan,best.liveTail,r.k),tail.dir/"inputs.txt",r.paths[0],root,
             0,1,prefix,r.m,best.calls-1);
    PhysicalRequest::Cache bound;
    for (I i=0;i<best.calls;++i) {
        const I physical=i+1==best.calls?best.tail:best.main;
        const I live=i+1==best.calls?best.liveTail:best.main;
        const auto list="request"+std::to_string(i)+"/inputs.txt";
        const auto image=trials.at(physical).dir.filename().string()+"/model.ftlpum";
        PhysicalRequest request(root/image,root/list,bound);
        requests.push_back(llvm::json::Object{{"index",i},{"row",i*best.main},
            {"live_rows",live},{"physical_rows",physical},{"byte_offset",2*r.k*i*best.main},
            {"byte_count",2*r.k*live},{"inputs",list},
            {"package",image},{"request_sha256",request.fingerprint()}});
    }
    auto describe=[&](const Result &candidate) {
        return llvm::json::Object{{"main_rows",candidate.choice.main},{"tail_rows",candidate.choice.tail},
            {"calls",candidate.choice.calls},{"estimated_cycles",candidate.estimatedCycles},
            {"static_cycles",candidate.work.staticCycles},{"mxm_slots",candidate.work.computeSlots},
            {"static_net_mxm_pct",candidate.work.mxmPercent(p)}};
    };
    llvm::json::Object result{{"format","ftlpu.row_program.v1"},{"root",root.filename().string()},
        {"status","verified_static_only"},{"dtype","bf16"},{"rows",r.m},{"width",r.k},
        {"identity",stripeIdentity(r,args)},{"binding_policy",stripePolicy(args)},
        {"matrix_word",p.word},{"acc_rows",p.accRows},{"live_accumulators",p.liveAcc},
        {"row_limit",p.limit()},{"alignment",p.alignment},{"saturation_rows",p.saturationRows()},
        {"bandwidth_MBps",p.peakMBps},{"efficiency_percent",p.efficiencyPercent},
        {"ingress_override_MBps",args.rowIngressMBps},{"egress_override_MBps",args.rowEgressMBps},
        {"trial_budget",args.rowTrials},{"main_rows",best.main},{"tail_rows",best.tail},
        {"selection_policy",args.rowAllowNetRegression?"min_estimated_cycles":"preserve_baseline_net_mxm"},
        {"baseline",describe(baseline)},{"unconstrained",describe(fastest)},
        {"constrained",describe(qualified)},{"mxm_units",p.units},
        {"static_net_mxm_pct",selected.work.mxmPercent(p)},
        {"padding",best.padding()},{"estimated_cycles",selected.estimatedCycles},
        {"static_cycles",selected.work.staticCycles},
        {"weight_bytes",best.cost([&](I n){return trials.at(n).bytes;})},
        {"candidates",std::move(ranks)},{"variants",std::move(variants)},
        {"requests",std::move(requests)}};
    std::string json;
    llvm::raw_string_ostream stream(json);
    stream<<llvm::formatv("{0:2}\n",llvm::json::Value(std::move(result)));
    auto out=rs::create(file);
    out<<json;
    out.close();
    return 0;
}

// Fixed arithmetic-independent requests have no cross-call operands.
// Share the final byte collector with projected graphs. Shape and input
// provenance are mandatory for this entry, including the ragged last row.
static int replayStripes(mlir::ModuleOp mod,const Args &args,const Target &target) {
    check(args.input_stage==InputStage::Kernel && !args.emit_plan && !args.emitDeviceTasks &&
          args.input_plan.empty() && args.deviceTaskInputs.empty() &&
          !args.target_config.empty() && !args.emit_operator_map && args.triton.manifest.empty() &&
          !args.kv_cache_capacity && !args.decode_past_len && !args.decode_current_len,
          "replay needs a stateless row Kernel and target");
    const Region region(mod);
    const auto bounds=problem(region,target,args);
    const auto identity=stripeIdentity(region,args);
    const auto doc=document(args.rowManifest);
    auto obj=doc.getAsObject();
    check(obj && obj->getString("format")==llvm::StringRef("ftlpu.row_program.v1") &&
          obj->getString("dtype")==llvm::StringRef("bf16") && obj->getInteger("rows")==region.m &&
          obj->getInteger("width")==region.k &&
          obj->getString("identity")==llvm::StringRef(identity),
          "row program input or shape changed");
    const auto jobs=obj->getArray("requests");
    const I main=obj->getInteger("main_rows").value_or(0);
    const I tail=obj->getInteger("tail_rows").value_or(0);
    const auto ranked=ftlpu::compiler::plan::rankRowTiles(bounds);
    const auto chosen=std::find_if(ranked.begin(),ranked.end(),
        [&](const Choice &c){return c.main==main && c.tail==tail;});
    check(jobs && chosen!=ranked.end() && I(jobs->size())==chosen->calls,"invalid row extent");
    const auto root=fs::absolute(args.output);
    check(!fs::exists(root) && fs::create_directories(root),"choose a new output directory");
    auto extent=[&](I i) {
        const bool last=i+1==chosen->calls;
        const I start=i*main,physical=last?tail:main,live=last?chosen->liveTail:main;
        auto item=(*jobs)[i].getAsObject();
        check(item && item->getInteger("index")==i && item->getInteger("row")==start &&
              item->getInteger("live_rows")==live && item->getInteger("physical_rows")==physical &&
              item->getInteger("byte_offset")==2*region.k*start &&
              item->getInteger("byte_count")==2*region.k*live,"inconsistent row output extent");
        return item;
    };
    if(!args.row.collect()) {
        const I start=args.row.call, count=args.row.count;
        check(start>=0 && count>0 && count<=chosen->calls && start<=chosen->calls-count,
              "missing or out-of-range row call");
        check(obj->getString("binding_policy")==llvm::StringRef(stripePolicy(args)),
              "stripe policy mismatch or missing launch contract");
        const auto archive=fs::absolute(args.rowManifest.string()+".d");
        PhysicalRequest::Cache cache;
        for(I i=start;i<start+count;++i) {
            const auto job=extent(i);
            const I n=i+1==chosen->calls?tail:main;
            const auto list="request"+std::to_string(i)+"/inputs.txt";
            const auto image="m"+std::to_string(n)+"/model.ftlpum";
            check(job->getString("package")==llvm::StringRef(image) &&
                  job->getString("inputs")==llvm::StringRef(list),"wrong stripe request paths");
            PhysicalRequest request(archive/image,archive/list,cache);
            check(job->getString("request_sha256")==llvm::StringRef(request.fingerprint()),
                  "stripe physical inputs or package changed");
            auto child=root;
            if(args.row.count>1) {
                child/=std::to_string(i);
                check(fs::create_directory(child),"cannot stage stripe");
            }
            request.publish(child,i,chosen->calls,I(rs::byte_count(n,region.k)),identity,
                            {*job->getInteger("live_rows"),region.k,region.h,3,true});
        }
        finishBatch(root,args.row,identity,0,0);
        return 0;
    }
    const row_files::RowSelection selection(chosen->calls,region.m,args.row.outputStarts,
        [&](I i) {
            const auto row=extent(i);
            return std::make_pair(*row->getInteger("row"),*row->getInteger("live_rows"));
        },[](I,auto){});
    row_files::publishSelection(selection,root,identity);
    if(!args.row.assemble)return 0;
    const auto part=root/"output0.bin.partial";
    auto out=rs::create(part);
    rs::RowCollector sink(selection.rows,2*region.k,out);
    Array outputs;
    for(const auto &stripe:selection.stripes) {
        const I i=stripe.call;
        const auto row=extent(i);
        const I physical=*row->getInteger("physical_rows");
        const I live=*row->getInteger("live_rows");
        const auto file=args.row.results/std::to_string(i)/"output0.bin";
        const auto bytes=rs::byte_count(physical,region.k);
        check(fs::is_regular_file(file) && fs::file_size(file)==bytes,"wrong physical row output size");
        auto data=row_files::read(file,0,bytes);
        outputs.push_back(Json{{"call",i},{"output_sha256",row_files::hashBytes(data)},{"live",live}});
        sink.append(stripe.offset,live,physical,data);
    }
    sink.finish();
    out.close();
    check(bool(out),"incomplete output");
    Json report{{"format","logical-row-results-v1"},
        {"identity",identity},{"device_execution",false},{"direct_ddr",false},
        {"dtype","bf16"},{"output_sha256",row_files::hashFile(part)},{"rows",selection.rows},
        {"output_stripes",I(selection.stripes.size())},{"calls",std::move(outputs)}};
    if(selection.explicitSelection) {
        report["format"]="selected-row-results-v1";
        report["selection_sha256"]=row_files::hashFile(root/"row_selection.json");
    }
    record(root/"assembly.json",std::move(report));
    fs::rename(part,root/(selection.explicitSelection?"selected.bin":"output0.bin"));
    return 0;
}
} // namespace row_program

static int emitRowProgram(mlir::ModuleOp mod,const Args &args,
                          const ftlpu::compiler::target::LPUTargetModel &target) {
    return row_program::run(mod,args,target);
}
