// The public row-program entry point also admits closed, stateless
// projected attention. A group shares all K/V but never splits the
// normalization domain. Dry runs are explicitly separated from calls.
namespace row_program {
namespace fc=ftlpu::compiler;
static bool projected(mlir::ModuleOp mod) {
    bool found=false;
    mod.walk([&](fc::kernel::FlashAttentionOp){found=true;});
    return found;
}

static void verifyImage(const Json &,const Json &,const fs::path &);
#include "ProjectedRowImages.inc"

static std::string policy(const Args &args) {
    return std::to_string(int(args.mxm_execution_policy))+"|"+args.sxm_architecture+"|"+
           std::to_string(int(args.icu_compression))+"|"+std::to_string(int(args.attention_schedule));
}

// Baseline and one candidate per capacity class. Limit probing to
// distinct physical row counts. A partial last call has no dummy keys.
static std::vector<Choice> queryTrials(const Problem &p,const Target &target,I width,I limit) {
    auto all=fc::plan::rankRowTiles(p);
    std::vector<Choice> trials;
    std::set<I> seen;
    auto add=[&](I n) {
        if(I(trials.size())>limit)return;
        for(auto &c:all)if(c.main==n && seen.insert(n).second) {
            trials.push_back(c);
            break;
        }
    };
    add(p.word);
    add(all.front().main);
    const I bound=fc::plan::panelQueryWords(target,p.rows,width);
    add(std::min(bound*p.word,all.front().main));
    add(p.units*p.word);
    for(const auto &c:all)if(I(trials.size())<=limit)add(c.main);
    check(!trials.empty(),"no query extent");
    return trials;
}

struct QuerySearch {
    const Args &args;
    const Target &target;
    const fs::path dir;
    std::map<I,Trial> trials;
    Array candidates,variants;
    Result baseline,winner;
    I heads=0;

    // Keep the independently compiled cold trial. Holding K/V can put
    // pressure on the live softmax columns. Require both the full physical
    // proof and a non-regression *without* assuming any cross-call hit.
    Json tryResident(const Problem &p,I rows,I width,Trial &selected) const {
        namespace rt=ftlpu::software::runtime;
        namespace hold=fc::target::row_residency;
        Json info{{"selected",false},{"base_cycles",selected.cycles}};
        if(rows>p.word || p.rows<=p.word || p.units<4 ||
           target.memory().banks_per_slice!=2 || !fc::target::NativeProjectionTiming::fits(target))
            return info;
        try {
            Trial t;
            t.dir=dir/("hold"+std::to_string(rows));
            check(fs::create_directory(t.dir),"expected a fresh lifetime trial");
            for(auto name:{"kernel.mlir","q.shape","kv.shape","shapes.list"})
                images::copy(selected.dir/name,t.dir/name);
            Args child=args;
            child.probeInputResidency=true;
            compileTrial(child,t.dir,t.dir/"kernel.mlir",t.dir/"shapes.list");
            check(fs::exists(t.dir/"model.ftlpum") && !fs::exists(t.dir/"task1.ftlpu"),
                  "retained context needs one image");
            auto image=readTrial(t,target);
            hostTraffic(t,image,p,target,args);
            info["trial_cycles"]=t.cycles;
            check(t.slots==selected.slots && t.cycles>0 && t.cycles<=selected.cycles &&
                  t.uploadBytes<=selected.uploadBytes && t.downloadBytes<=selected.downloadBytes &&
                  t.startup<=selected.startup && t.download<=selected.download,
                  "retention increases standalone work or service time");
            auto graph=document(t.dir/"graph_plan.json");
            auto *plan=graph.getAsObject();
            check(plan && images::complete(*plan,rows,p.rows,width),"incomplete retained operand map");
            auto &map=*plan->getArray("input_sources");
            hold::Footprint footprint(image);
            check(footprint.rejection().empty(),"unknown retained image footprint");
            std::set<std::uint32_t> seen;
            I views=0;
            for(const auto &b:image.bindings) {
                check(!b.paged_weight,"paged operand in retained context");
                if(b.access!=rt::BindingAccess::Input)continue;
                check(b.index<map.size() && seen.insert(b.index).second,"bad retained binding");
                const auto arg=*map[b.index].getAsObject()->getInteger("logical_argument");
                if(arg!=1 && arg!=2)continue;
                check(b.element_type==rt::BindingElementType::BF16 &&
                      b.layout==rt::BindingLayout::Fp16PairPlanar && footprint.survives(image,b),
                      "key or value overwritten before the next call");
                ++views;
            }
            check(seen.size()==map.size() && views>0,"missing retained view");
            info["selected"]=true;
            info["stable_views"]=views;
            selected=std::move(t);
        } catch(const std::runtime_error &e) {
            info["reason"]=std::string(e.what());
        } catch(const std::invalid_argument &e) {
            info["reason"]=std::string(e.what());
        }
        return info;
    }

    bool probe(const Problem &p,I rows,I width,const attention_tiles::QueryEmitter &emit) {
        if(auto it=trials.find(rows);it!=trials.end())return it->second.error.empty();
        auto &t=trials[rows];
        t.dir=dir/("q"+std::to_string(rows));
        check(fs::create_directory(t.dir),"expected fresh probe directory");
        llvm::errs()<<"row program: verifying Q="<<rows<<" KV="<<p.rows<<"\n";
        try {
            // The projected operands do not exist until their device calls
            // finish. Only size matters here. No placeholder may be replayed
            // as an actual call, which always binds its producer receipts.
            const auto kernel=t.dir/"kernel.mlir";
            emit(rows,kernel);
            const auto file=[&](const char *name,I n) {
                const auto bytes=row_files::Image::checkedBytes(n,2*width);
                std::ofstream out(t.dir/name,std::ios::binary);
                out.seekp(bytes-1);
                out.put('\0');
                out.close();
                check(bool(out),"cannot size shape probe");
            };
            file("q.shape",rows);
            file("kv.shape",p.rows);
            row_files::text(t.dir/"shapes.list","q.shape\nkv.shape\nkv.shape\n");
            compileTrial(args,t.dir,kernel,t.dir/"shapes.list");
            check(fs::exists(t.dir/"model.ftlpum") && !fs::exists(t.dir/"task1.ftlpu"),
                  "context requires a verified single image");
            auto image=readTrial(t,target);
            check(t.slots>0 && t.cycles>0 && Problem::ceilDiv(t.slots,p.units)<=t.cycles,
                  "invalid native context workload");
            for(const auto &binding:image.bindings)
                check(!binding.paged_weight,"unexpected external context weight");
            hostTraffic(t,image,p,target,args);
            auto residency=tryResident(p,rows,width,t);
            variants.push_back(Json{{"rows",rows},{"cycles",t.cycles},{"mxm_slots",t.slots},
                {"residency",std::move(residency)},
                {"upload_bytes",t.uploadBytes},{"download_bytes",t.downloadBytes},
                {"available_tx_lanes",t.txLanes},{"minimum_output_batches",t.drainBatches},
                {"estimated_startup",t.startup},{"estimated_download",t.download},
                {"kernel_sha256",row_files::hashFile(kernel)},
                {"task_sha256",row_files::hashFile(t.dir/"task0.ftlpu")}});
            return true;
        } catch(const std::runtime_error &e) {
            t.error=e.what();
        } catch(const std::invalid_argument &e) {
            t.error=e.what();
        }
        llvm::errs()<<"row program: Q="<<rows<<" rejected: "<<t.error<<"\n";
        variants.push_back(Json{{"rows",rows},{"reason",t.error}});
        return false;
    }

    // A logical view is not priced as a whole DDR transfer. Re-run the
    // shared physical ingress cost on the non-resident inputs, including
    // copies on both sides, word padding and the actual startup charge.
    struct Savings { I logical=0,physical=0,clocks=0; };
    Savings retained(I source,I dest,const Problem &p,I width) const {
        const I keys=p.rows;
        namespace rt=ftlpu::software::runtime;
        namespace hold=fc::target::row_residency;
        const auto &a=trials.at(source).dir,&b=trials.at(dest).dir;
        auto ap=document(a/"graph_plan.json"),bp=document(b/"graph_plan.json");
        auto *x=ap.getAsObject(),*y=bp.getAsObject();
        if(!x || !y || !images::complete(*x,source,keys,width) ||
           !images::complete(*y,dest,keys,width))return {};
        auto first=rt::read_binary_program(a/"task0.ftlpu");
        auto second=rt::read_binary_program(b/"task0.ftlpu");
        if(first.target_abi!=second.target_abi)return {};
        const hold::Footprint f(first),g(second);
        if(!f.rejection().empty() || !g.rejection().empty())return {};
        const auto view=[](const Json &m,const auto &port) {
            auto &data=*m.getArray("input_sources");
            check(port.index<data.size(),"missing row view");
            auto &value=*data[port.index].getAsObject();
            return std::make_pair<I,I>(value.getInteger("logical_argument").value_or(-1),
                                       value.getInteger("source_offset").value_or(-1));
        };
        std::map<std::pair<I,I>,const rt::BinaryBinding*> available;
        for(const auto &port:first.bindings) if(port.access==rt::BindingAccess::Input) {
            auto id=view(*x,port);
            if((id.first==1 || id.first==2) && port.layout==rt::BindingLayout::Fp16PairPlanar &&
               port.element_type==rt::BindingElementType::BF16 && f.survives(first,port))
                check(available.emplace(id,&port).second,"repeated retained source");
        }
        std::set<std::uint32_t> held;
        I bytes=0;
        for(const auto &port:second.bindings) if(port.access==rt::BindingAccess::Input) {
            auto it=available.find(view(*y,port));
            if(it!=available.end() && rt::bindings_physically_alias(*it->second,port) &&
               g.disjointIngress(second,port)) {
                check(port.byte_size<=std::uint64_t(INT64_MAX-bytes),"row session size overflow");
                check(held.insert(port.index).second,"repeated retained binding");
                bytes+=I(port.byte_size);
            }
        }
        if(held.empty())return {};
        Trial warm;
        const auto &cold=trials.at(dest);
        hostTraffic(warm,second,p,target,args,held);
        check(warm.uploadBytes<cold.uploadBytes && warm.startup<=cold.startup &&
              warm.downloadBytes==cold.downloadBytes && warm.download==cold.download,
              "invalid retained service estimate");
        return {bytes,cold.uploadBytes-warm.uploadBytes,cold.startup-warm.startup};
    }

    struct Execution {
        Savings repeat,tail;
        I wave=1,storage=0;
    };
    std::map<I,Execution> executions;

    Execution schedule(const Problem &p,I width,Choice c) const {
        Execution e;
        if(!args.rowStorageBytes)return e;
        if(c.calls>2)e.repeat=retained(c.main,c.main,p,width);
        if(c.calls>1)e.tail=retained(c.main,c.liveTail,p,width);
        const bool proven=e.tail.logical && (c.calls==2 || e.repeat.logical);
        using Graph=fc::plan::ProjectedAttentionProgram;
        auto graph=Graph::withinBudget(p.rows,heads,width,p.word,c.main,args.rowStorageBytes,proven);
        e.wave=graph.wave;
        e.storage=graph.storage.allocated;
        return e;
    }
    attention_tiles::QueryChoice layout(Problem p,I numHeads,I width,const attention_tiles::QueryEmitter &emit) {
        const I main=choose(p,numHeads,width,emit);
        const auto &e=executions.at(main);
        return {main,e.wave,args.rowStorageBytes,e.storage};
    }

    I choose(Problem p,I numHeads,I width,const attention_tiles::QueryEmitter &emit) {
        heads=numHeads;
        p.peakMBps=serviceRate(target,args);
        p.efficiencyPercent=100;
        for(auto c:queryTrials(p,target,width,args.rowTrials)) {
            Json item{{"main_rows",c.main},{"tail_live",c.liveTail},{"calls",c.calls},
                      {"estimated_screen_cost",c.estimated}};
            if(args.rowStorageBytes) {
                using Graph=fc::plan::ProjectedAttentionProgram;
                const auto bytes=Graph::make(p.rows,numHeads,width,p.word,c.main).storage.allocated;
                item["minimum_storage_bytes"]=bytes;
                if(bytes>args.rowStorageBytes) {
                    check(baseline.choice.calls>0,"baseline exceeds logical row storage budget");
                    item["status"]="storage_limited";
                    candidates.push_back(std::move(item));
                    continue;
                }
            }
            if((c.calls>1 && !probe(p,c.main,width,emit)) || !probe(p,c.liveTail,width,emit)) {
                item["status"]="rejected";
                const auto &bad=trials.at(c.calls>1 && !trials.at(c.main).error.empty()?c.main:c.liveTail);
                item["reason"]=bad.error;
                // A failed control is not license to redefine the no-regression baseline.
                check(c.main!=p.word,"single-word control was rejected: "+bad.error);
            } else {
                auto sum=[&](I Trial::*field){return sumTrials(trials,c,field,c.liveTail);};
                const I cycles=sum(&Trial::cycles),slots=sum(&Trial::slots);
                // Every context output is consumed by O. Charge even the
                // last download, including all physical replicas and tails.
                const auto exec=schedule(p,width,c);
                check(executions.emplace(c.main,exec).second,"duplicate row program");
                const auto savings=fc::plan::RowSessionTraffic::counts(c.calls,exec.wave);
                const I coldUpload=sum(&Trial::startup),download=sum(&Trial::download);
                const I coldBytes=sum(&Trial::uploadBytes);
                const I upload=savings.charge(coldUpload,exec.repeat.clocks,exec.tail.clocks);
                const I sent=savings.charge(coldBytes,exec.repeat.physical,exec.tail.physical);
                if(args.rowStorageBytes) {
                    item["storage_bytes"]=exec.storage;
                    item["query_groups_per_session"]=exec.wave;
                    item["repeat_handoffs"]=savings.repeat;
                    item["tail_handoffs"]=savings.tail;
                    item["cold_upload_bytes"]=coldBytes;
                    item["cold_estimated_startup"]=coldUpload;
                    item["avoided_upload_bytes"]=coldBytes-sent;
                }
                check(upload<=INT64_MAX-cycles && download<=INT64_MAX-cycles-upload,
                      "context price overflow");
                const I cost=cycles+upload+download;
                Result result{c,{p.rows,slots,cycles},cost};
                if(!baseline.choice.calls)baseline=result;
                // Same semantic work and same number of Compute slots.
                // This rejects extra padded Compute as a speedup, and also
                // protects arithmetic per clock when launch counts differ.
                const bool comparable=slots==baseline.work.computeSlots;
                const bool passes=comparable && cycles<=baseline.work.staticCycles;
                if(comparable && (passes || args.rowAllowNetRegression))winner.consider(result);
                item["status"]=!comparable?"different_work":passes?"verified":"slower_net";
                item["preserves_baseline_net_mxm"]=passes;
                item["static_cycles"]=cycles;
                item["mxm_slots"]=slots;
                item["static_net_mxm_pct"]=100.*slots/p.units/cycles;
                item["upload_bytes"]=sent;
                item["download_bytes"]=sum(&Trial::downloadBytes);
                item["estimated_startup"]=upload;
                item["estimated_download"]=download;
                item["estimated_cycles"]=cost;
            }
            candidates.push_back(std::move(item));
        }
        check(winner.choice.calls>0,"no verified query strategy");
        return winner.choice.main;
    }
};

static void verifyImage(const Json &saved,const Json &binding,const fs::path &dir) {
    const auto task=row_files::hashFile(dir/"task0.ftlpu");
    bool match=false;
    for(auto &variant:*saved.getArray("variants")) {
        const auto *v=variant.getAsObject();
        if(v && v->getString("kernel_sha256")==binding.getString("kernel_sha256") &&
           v->getString("task_sha256")==llvm::StringRef(task))match=true;
    }
    check(match && !fs::exists(dir/"task1.ftlpu"),"context replay differs from dry run");
}

// A caller may explicitly supply a selected standalone Kernel template
// and its own complete logical operands. Never issue producer receipts
// for independent layers, since they do not prove an upstream execution.
static int standalone(mlir::ModuleOp mod,const Args &args,const Json &saved,
                      const fs::path &archive,const fs::path &file,const std::string &kernel) {
    auto funcs=mod.getOps<mlir::func::FuncOp>();
    check(llvm::hasSingleElement(funcs) &&
          llvm::hasSingleElement((*funcs.begin()).getOps<fc::kernel::FlashAttentionOp>()) &&
          (*funcs.begin()).getNumArguments()==3,"expected the selected standalone context Kernel");
    auto op=*(*funcs.begin()).getOps<fc::kernel::FlashAttentionOp>().begin();
    auto q=attention_tiles::tensor(op.getQuery());
    auto k=attention_tiles::tensor(op.getKey());
    check(q.getRank()==4 && k.getRank()==4 && q.getElementType().isBF16() &&
          q.getDimSize(0)==1 && q.getDimSize(2)==1 && q.getDimSize(3)<=65536 &&
          q.getDimSize(1)<=65536 && k.getDimSize(1)<=(I(1)<<31),
          "expected a single-head BF16 query");
    const auto root=archive.parent_path()/"program";
    check(saved.getString("program_sha256")==llvm::StringRef(row_files::hashFile(root/"program.json")),
          "selected program changed");
    auto plan=document(root/"program.json");
    auto *typed=plan.getAsObject();
    check(typed && typed->getInteger("rows")==k.getDimSize(1) &&
          typed->getInteger("width")==q.getDimSize(3),"selected template shape mismatch");
    std::ifstream list(args.logical_inputs);
    std::array<fs::path,3> operands;
    std::string line;
    Array hashes;
    size_t index=0;
    while(std::getline(list,line)) {
        if(!line.empty() && line.back()=='\r')line.pop_back();
        if(line.empty())continue;
        check(index<operands.size(),"unexpected context operand");
        auto path=fs::absolute(args.logical_inputs).parent_path()/line;
        operands[index++]=path;
        hashes.push_back(row_files::hashFile(path));
    }
    check(index==operands.size() && !list.bad(),"need three logical operands");
    Json binding{{"format","standalone-context-v1"},{"kernel_sha256",kernel},
                 {"logical_sha256",std::move(hashes)},{"direct_ddr",false},
                 {"output_bytes",row_files::Image::checkedBytes(q.getDimSize(1),2*q.getDimSize(3))}};
    check(!fs::exists(file) && fs::create_directories(file),"choose a new output directory");
    check(images::bind(saved,binding,archive,root,file,k.getDimSize(1),q.getDimSize(3),&operands),"no reusable image for this Kernel");
    verifyImage(saved,binding,file);
    PhysicalRequest::Cache cache;
    PhysicalRequest call(file/"model.ftlpum",file/"inputs.txt",cache);
    binding["request_sha256"]=call.fingerprint();
    record(file/"standalone.json",std::move(binding));
    return 0;
}

#include "RowSession.inc"

static int emitProjected(mlir::ModuleOp mod,const Args &args,const Target &target) {
    check(args.input_stage==InputStage::Kernel && !args.emit_plan && !args.emitDeviceTasks &&
          args.input_plan.empty() && args.deviceTaskInputs.empty() && !args.target_config.empty() &&
          args.triton.manifest.empty() && !args.kv_cache_capacity && !args.decode_past_len &&
          !args.decode_current_len && !args.emit_operator_map && !args.explicit_ffn_schedule &&
          args.projection_paging.empty() && !args.projection_rope_overlap_specified &&
          !args.common_barrier && args.weight_bank<0,
          "use a stateless Kernel, target and compatible row options");
    const auto kernel=row_files::hashFile(args.input),config=row_files::hashFile(args.target_config);
    auto file=fs::absolute(args.output);
    if(args.rowManifest.empty()) {
        const auto root=file.parent_path()/(file.filename().string()+".d");
        check(!fs::exists(file) && !fs::exists(root) && fs::create_directories(root/"cost-only"),
              "choose a new manifest path");
        QuerySearch search{args,target,root/"cost-only"};
        const auto plan=root/"program";
        attention_tiles::partition(mod,target,plan,args.row,
            [&](Problem p,I h,I w,const auto &emit){return search.layout(p,h,w,emit);});
        const auto &best=search.winner;
        const auto program=row_files::hashFile(plan/"program.json");
        auto dims=document(plan/"tiles.json");
        auto *tiles=dims.getAsObject();
        check(tiles && tiles->getInteger("rows") && tiles->getInteger("width"),"missing typed template shape");
        Array templates;
        const auto &c=best.choice;
        for(auto n:std::set<I>{c.calls>1?c.main:c.liveTail,c.liveTail})
            images::exportOne(search.trials.at(n),n,*tiles->getInteger("rows"),*tiles->getInteger("width"),
                              root/"contexts",templates);
        Json manifest{{"format","projected-row-program-v1"},{"kernel_sha256",kernel},
            {"context_templates",std::move(templates)},{"policy",policy(args)},
            {"target_sha256",config},{"program_sha256",program},{"heads",search.heads},
            {"group",best.choice.main},{"tail_live",best.choice.liveTail},
            {"context_calls_per_head",best.choice.calls},
            {"baseline_group",search.baseline.choice.main},
            {"trial_budget",args.rowTrials},{"ingress_override_MBps",args.rowIngressMBps},
            {"egress_override_MBps",args.rowEgressMBps},{"service_MBps",serviceRate(target,args)},
            {"allow_net_regression",args.rowAllowNetRegression},
            {"static_cycles_per_head",best.work.staticCycles},
            {"mxm_slots_per_head",best.work.computeSlots},{"estimated_cycles_per_head",best.estimatedCycles},
            {"scope","context only, independent static trials, includes priced host transfers"},
            {"direct_ddr",false},{"device_execution",false},
            {"candidates",std::move(search.candidates)},{"variants",std::move(search.variants)}};
        if(args.rowStorageBytes) {
            auto graph=document(plan/"program.json");
            auto *obj=graph.getAsObject();
            check(obj && obj->getInteger("logical_storage_bytes"),"missing row storage");
            const I wave=obj->getInteger("query_groups_per_session").value_or(1);
            manifest["storage_budget_bytes"]=args.rowStorageBytes;
            manifest["storage_allocated_bytes"]=*obj->getInteger("logical_storage_bytes");
            manifest["query_groups_per_session"]=wave;
            const auto &e=search.executions.at(c.main);
            check(e.wave==wave && e.storage==*obj->getInteger("logical_storage_bytes"),
                  "session cost differs from emitted traversal");
            manifest["reusable_repeat_bytes"]=e.repeat.logical;
            manifest["reusable_tail_bytes"]=e.tail.logical;
            manifest["session_strategy"]=wave>1?"head_major":
                (!e.tail.logical || (c.calls>2 && !e.repeat.logical))?"no_common_lifetime":"storage_limited";
            manifest["scope"]="context only, estimated transfers for emitted sessions, cold if run separately";
        }
        if(!args.logical_inputs.empty()) {
            row_files::Request req=args.row;
            req.manifest=args.logical_inputs;req.kernel=args.input;req.target=args.target_config;
            row_files::Arguments checked(*mod.getOps<mlir::func::FuncOp>().begin(),req,plan);
            manifest["identity"]=checked.identity;
        }
        record(file,std::move(manifest));
        return 0;
    }

    auto doc=document(args.rowManifest);
    const auto *saved=doc.getAsObject();
    check(saved && saved->getString("format")==llvm::StringRef("projected-row-program-v1") &&
          ((args.row.call<0 && !args.row.collect()) || saved->getString("kernel_sha256")==llvm::StringRef(kernel)) &&
          saved->getString("target_sha256")==llvm::StringRef(config),"row program source mismatch");
    if(saved->get("policy") || saved->get("context_templates"))
        check(saved->getString("policy")==llvm::StringRef(policy(args)) &&
              saved->getArray("context_templates"),"row program policy mismatch");
    const auto group=saved->getInteger("group").value_or(0);
    check(group>0 && group<=65536 && saved->getArray("variants"),"invalid query group");
    auto archive=fs::absolute(args.rowManifest);
    archive=archive.parent_path()/(archive.filename().string()+".d")/"contexts";
    if(!args.rowSession.empty()) {
        check(saved->getString("kernel_sha256")==llvm::StringRef(kernel) && projected(mod),
              "session needs the original projected Kernel");
        return linkRowSession(*saved,archive,args.rowSession,file);
    }
    if(args.row.call<0 && !args.row.collect())return standalone(mod,args,*saved,archive,file,kernel);
    const I wave=saved->getInteger("query_groups_per_session").value_or(1);
    const I storage=saved->getInteger("storage_budget_bytes").value_or(0);
    check(wave>=1 && wave<=64 && storage>=0 &&
          ((!saved->get("query_groups_per_session") && !saved->get("storage_budget_bytes") &&
           !saved->get("storage_allocated_bytes")) ||
           (saved->getInteger("query_groups_per_session") && storage>0 &&
            saved->getInteger("storage_allocated_bytes").value_or(0)>0 &&
            *saved->getInteger("storage_allocated_bytes")<=storage)),
          "invalid row session policy");
    auto request=args.row;
    if(request.collect() || request.count>1) {
        request.expectedProgram=saved->getString("program_sha256").value_or("").str();
        request.expectedIdentity=saved->getString("identity").value_or("").str();
        check(!request.expectedIdentity.empty() && !request.expectedProgram.empty(),
              "result assembly or batch requires a manifest bound to logical inputs");
    }
    // Rebuild the typed program from the original verified Kernel. The
    // manifest selects an extent, never instructions, addresses or paths.
    const auto selection=attention_tiles::partition(mod,target,file,request,
        [&](Problem,I,I,const auto &){return attention_tiles::QueryChoice{
                  group,wave,storage,saved->getInteger("storage_allocated_bytes").value_or(0)};});
    const auto digest=row_files::hashFile(file/"program.json");
    check(saved->getString("program_sha256")==llvm::StringRef(digest),"row program layout mismatch");

    if(request.collect())return 0;
    PhysicalRequest::Cache cache;
    for(I j=0;j<request.count;++j) {
        const I index=request.call+j;
        const bool contextCall=selection.contexts.at(j);
        const auto child=request.count==1?file:file/std::to_string(index);
        auto info=document(child/"binding.json");
        const auto *binding=info.getAsObject();
        check(binding && binding->getString("kernel"),"invalid call descriptor");
        if(saved->get("identity"))check(binding->getString("identity")==saved->getString("identity"),
                                      "row program inputs changed");
        const auto name=binding->getString("kernel")->str();
        const auto destination=child/"device";
        check(fs::create_directory(destination),"cannot create row-call directory");
        const bool reused=contextCall && images::bind(*saved,*binding,archive,child,destination,selection.keys,selection.width);
        if(!reused)compileTrial(args,destination,child/name,child/"inputs.txt");
        check(fs::exists(destination/"model.ftlpum"),"row call needs a loadable package");
        if(contextCall)verifyImage(*saved,*binding,destination);
        check(binding->getInteger("output_bytes").has_value() && binding->getString("identity"),
              "no physical row launch extent");
        PhysicalRequest launch(destination/"model.ftlpum",destination/"inputs.txt",cache);
        record(destination/"row_replay.json",Json{{"call",index},{"reused_context_image",reused},
               {"program_sha256",digest},
               {"binding_sha256",row_files::hashFile(child/"binding.json")},
               {"package_sha256",launch.image}});
        launch.publish(child,index,selection.calls,*binding->getInteger("output_bytes"),
                       binding->getString("identity")->str(),selection.work.at(j));
    }
    bool linked=false;
    if(wave>1 && request.count>1 && request.count<=wave && selection.contexts.front()) {
        auto program=document(file/"program.json");
        auto *graph=program.getAsObject();
        const auto *sessions=graph?graph->getArray("sessions"):nullptr;
        check(sessions,"missing row session boundaries");
        for(const auto &next:*sessions) {
            const auto *item=next.getAsObject();
            if(!item || item->getInteger("first")!=request.call || item->getInteger("count")!=request.count)
                continue;
            std::string paths;
            for(I j=0;j<request.count;++j)paths+=std::to_string(request.call+j)+"\n";
            auto list=file/"session_calls.txt";
            row_files::text(list,paths);
            linkRowSession(*saved,archive,list,file/"session");
            linked=true;
            break;
        }
    }
    finishBatch(file,request,request.expectedIdentity,selection.uniqueBytes,selection.referencedBytes,linked);
    return 0;
}
} // namespace row_program
