// Materialize whole-device launches at the cuts chosen by the symbolic Plan.
// Keep all ranges half-open. An affine FU domain must fit intact in its launch.
static uint64_t scheduleField(mlir::Operation *op,llvm::StringRef name,uint64_t fallback=0) {
    auto a=op->getAttrOfType<mlir::IntegerAttr>(name);
    if (!a) return fallback;
    if (a.getInt()<0) throw std::runtime_error("negative Schedule timing field "+name.str());
    return a.getInt();
}

static void writeDeviceTaskImages(mlir::ModuleOp module,const std::filesystem::path& manifest,bool verify,
                                  const std::filesystem::path& inputList) {
    namespace rt=ftlpu::software::runtime;
    namespace fc=ftlpu::compiler;
    std::vector<uint64_t> starts{0};
    std::map<uint64_t,std::string> cutTiles;
    std::map<uint64_t,std::string> drains;
    std::map<uint64_t,std::map<uint64_t,uint64_t>> launches;
    module.walk([&](mlir::Operation *op) {
        auto name=op->getAttrOfType<mlir::StringAttr>("name");
        if (op->getName().getStringRef()=="ftlpu.schedule.native_w8_tile") {
            const auto fmt=op->getAttrOfType<mlir::StringAttr>("weight_format");
            // Match append_native_ws_tile: Load, Dequant, Compute, Backend,
            // plus Parameter for quantized weights. Budget each MXM separately.
            launches[scheduleField(op,"cycle")][scheduleField(op,"unit_id")]+=
                fmt && fmt.getValue()=="raw_bf16" ? 4 : 5;
        }
        if (op->getName().getStringRef()=="ftlpu.schedule.timeline" && name &&
            name.getValue().starts_with("imem.drain."))
            drains[scheduleField(op,"end")]=name.getValue().drop_front(11).str();
        if (op->getName().getStringRef()=="ftlpu.schedule.timeline" && name &&
            name.getValue().starts_with("device_task.drain.")) {
            starts.push_back(scheduleField(op,"end"));
            cutTiles.emplace(starts.back(),name.getValue().drop_front(18).str());
        }
    });
    // Materialization timelines include the stream setup margin. A drain
    // can trim that margin only. Each actual issue domain is checked below.
    module.walk([&](mlir::Operation *op) {
        if(op->getName().getStringRef()!="ftlpu.schedule.timeline")return;
        auto name=op->getAttrOfType<mlir::StringAttr>("name");
        if(!name || !name.getValue().starts_with("mem_materialize."))return;
        auto at=cutTiles.upper_bound(scheduleField(op,"start"));
        if(at!=cutTiles.end() && at->first<scheduleField(op,"end"))
            op->setAttr("start",mlir::Builder(module.getContext()).getI64IntegerAttr(at->first));
    });
    // Compact and native VXM use distinct frontends. Split at the last
    // fully drained tile between incompatible groups.
    constexpr uint64_t compactVxm=UINT64_MAX, nativeVxm=UINT64_MAX-1;
    std::map<uint64_t,bool> formats;
    module.walk([&](mlir::Operation *op) {
        auto type=op->getName().getStringRef();
        if(type=="ftlpu.schedule.vxm")++launches[scheduleField(op,"cycle")][compactVxm];
        // append_frames emits one NVX1 command per independent frame.
        // Resident repeats are encoded inside that command.
        if(type=="ftlpu.schedule.native_vxm_frames") {
            const auto frames=scheduleField(op,"frames");
            if (!frames || frames>ftlpu::kVxmProgramMaxRuns)
                throw std::runtime_error("one indivisible VXM frame domain exceeds the native image budget");
            launches[scheduleField(op,"cycle")][nativeVxm]+=frames;
        }
        if(type=="ftlpu.schedule.native_vxm_frames" || type=="ftlpu.schedule.vxm")
            formats.emplace(scheduleField(op,"cycle"),type=="ftlpu.schedule.native_vxm_frames");
    });
    for(auto it=formats.begin();it!=formats.end() && std::next(it)!=formats.end();++it) {
        auto next=std::next(it);
        if(next->second==it->second)continue;
        auto cut=cutTiles.upper_bound(it->first);
        if(cut!=cutTiles.end() && cut->first<=next->first)continue;
        auto drain=drains.upper_bound(next->first);
        if(drain==drains.begin() || std::prev(drain)->first<=it->first)
            throw std::runtime_error("incompatible VXM programs need an explicit tile drain");
        --drain;
        starts.push_back(drain->first);
        cutTiles.emplace(*drain);
    }
    // Only a Plan tile drain is a legal handoff. Internal transport drains
    // have no tensor lifetime boundary, even if all of their queues are idle.
    if (!launches.empty()) {
        std::set<std::string> tiles;
        module.walk([&](mlir::Operation *op) {
            // A later input preparation may start under an earlier drain.
            // It must stay in one image with the tile consuming it.
            if (op->getName().getStringRef()=="ftlpu.schedule.timeline") {
                if(auto label=op->getAttrOfType<mlir::StringAttr>("name")) {
                    tiles.insert(label.str());
                    auto base=label.getValue();
                    if (base.consume_back(".linear_projection")) tiles.insert(base.str());
                }
                auto at=drains.upper_bound(scheduleField(op,"start"));
                while (at!=drains.end() && at->first<scheduleField(op,"end")) {
                    if (cutTiles.count(at->first))
                        throw std::runtime_error("planned device cut "+std::to_string(at->first)+" crosses "+
                            op->getAttrOfType<mlir::StringAttr>("name").str()+" ["+
                            std::to_string(scheduleField(op,"start"))+","+
                            std::to_string(scheduleField(op,"end"))+")");
                    at=drains.erase(at);
                }
            }
            if (op->getName().getStringRef()=="ftlpu.schedule.binding")
                if (auto n=op->getAttrOfType<mlir::StringAttr>("name"); n && n.getValue().ends_with(".operand"))
                    tiles.insert(n.getValue().drop_back(8).str());
        });
        for (const auto &[at,tile]:cutTiles) drains[at]=tile;
        std::map<uint64_t,uint64_t> used;
        auto next=launches.begin();
        uint64_t previous=0;
        drains[UINT64_MAX]="";
        for (const auto &[end,tile]:drains) {
            if (end!=UINT64_MAX && !tiles.count(tile) && !cutTiles.count(end)) continue;
            std::map<uint64_t,uint64_t> portion;
            for (;next!=launches.end() && next->first<end;++next)
                for (const auto &[unit,cost]:next->second) portion[unit]+=cost;
            bool split=false;
            for (const auto &[unit,cost]:portion) {
                const auto limit=unit==compactVxm ? ftlpu::hw::kIcuVxmImemDepth :
                    unit==nativeVxm ? ftlpu::kVxmProgramMaxRuns : ftlpu::kMxmProgramMaxRuns;
                if (cost>limit)
                    throw std::runtime_error("no complete Plan drain within compute instruction budget");
                split|=used[unit]+cost>limit;
            }
            if (split) {
                starts.push_back(previous);
                cutTiles.emplace(previous,drains.at(previous));
                used.clear();
            }
            for (const auto &[unit,cost]:portion) used[unit]+=cost;
            if (cutTiles.count(end)) used.clear();
            previous=end;
        }
    }
    std::sort(starts.begin(),starts.end());
    if (std::adjacent_find(starts.begin(),starts.end())!=starts.end())
        throw std::runtime_error("duplicate device-task cut");
    llvm::json::Array images;
    auto directory=manifest.parent_path();
    if (!directory.empty()) std::filesystem::create_directories(directory);
    // A full projection graph has a large number of per-tile issues. Index
    // them once and clone only the selected image, retaining binding order.
    auto source=*module.getOps<mlir::func::FuncOp>().begin();
    std::vector<llvm::SmallVector<mlir::Operation*>> selected(starts.size());
    for (auto &item:source.front()) {
        const auto kind=item.getName().getStringRef();
        if (kind=="ftlpu.schedule.binding" || kind=="func.return") {
            for (auto& list:selected) list.push_back(&item);
            continue;
        }
        auto cycle=scheduleField(&item,kind=="ftlpu.schedule.timeline"?"start":"cycle");
        auto index=std::upper_bound(starts.begin(),starts.end(),cycle)-starts.begin()-1;
        selected.at(index).push_back(&item);
    }
    for (size_t i=0;i<starts.size();++i) {
        auto begin=starts[i],end=i+1<starts.size()?starts[i+1]:uint64_t(INT64_MAX);
        // Splitting starts fresh ICU frontends. The first task already has
        // the graph launch interval. Restore it on every subsequent launch,
        // shifting all consumers, producers and timeline markers together.
        const uint64_t launchCycles=i==0?0:fc::target::GraphWeightPaging::graph_launch_cycles;
        mlir::OwningOpRef<mlir::ModuleOp> task=mlir::ModuleOp::create(module.getLoc());
        (*task)->setAttrs(module->getAttrs());
        mlir::Builder builder(module.getContext());
        auto fn=llvm::cast<mlir::func::FuncOp>(source->cloneWithoutRegions());
        task->getBody()->push_back(fn);
        auto *body=fn.addEntryBlock();
        mlir::IRMapping mapping;
        mapping.map(source.getArguments(),body->getArguments());
        for (auto *item:selected[i]) {
            for(auto operand:item->getOperands())
                if(!mapping.contains(operand))
                    throw std::runtime_error("device-task cut crosses a Schedule SSA dependency");
            auto *op=item->clone(mapping);
            body->push_back(op);
            auto type=op->getName().getStringRef();
            if (type=="func.return") continue;
            if (type=="ftlpu.schedule.binding") {
                // Binding readiness is local to the program, just like the
                // MEM producers. Intermediate images never export results.
                if (op->hasAttr("ready_cycle")) {
                    auto ready=scheduleField(op,"ready_cycle");
                    if (ready && begin)
                        op->setAttr("ready_cycle",builder.getI64IntegerAttr(
                            ready<=begin?0:ready-begin+launchCycles));
                }
                continue;
            }
            bool timeline=type=="ftlpu.schedule.timeline";
            auto start=scheduleField(op,timeline?"start":"cycle");
            uint64_t last=start;
            if (timeline) {
                auto exclusiveEnd=scheduleField(op,"end");
                if (exclusiveEnd<=start) throw std::runtime_error("empty task timeline");
                last=exclusiveEnd-1;
            } else if (type=="ftlpu.schedule.mem_transfer" || type=="ftlpu.schedule.vxm" ||
                       type=="ftlpu.schedule.mxm_dequant" || type=="ftlpu.schedule.mxm_issue" ||
                       type=="ftlpu.schedule.sxm") {
                for (auto [count,interval]:{std::pair{"repeat_count","repeat_interval"},
                        std::pair{"group_count","group_interval"},std::pair{"wave_count","wave_interval"}})
                    last+=(scheduleField(op,count,1)-1)*scheduleField(op,interval);
            } else if (type=="ftlpu.schedule.native_vxm_frames") {
                last+=(scheduleField(op,"frames")-1)*scheduleField(op,"frame_interval");
                const auto repeats=scheduleField(op,"resident_count",1);
                if (!repeats) throw std::runtime_error("invalid native VXM repeat count");
                last+=(repeats-1)*scheduleField(op,"resident_interval",1);
            } else if (type=="ftlpu.schedule.native_w8_tile") {
                last+=scheduleField(op,"compute_offset")+fc::matmul::backend_offset()+scheduleField(op,"tokens")-1;
            } else throw std::runtime_error("device-task boundary analysis does not support "+type.str());
            if (start<begin || last>=end)
                throw std::runtime_error("device-task cut crosses "+type.str()+" ["+
                    std::to_string(start)+","+std::to_string(last)+"]");
            op->setAttr(timeline?"start":"cycle",builder.getI64IntegerAttr(start-begin+launchCycles));
            if (op->hasAttr("weight_ready_cycle")) {
                const auto ready=scheduleField(op,"weight_ready_cycle");
                if (ready<begin || ready>start)
                    throw std::runtime_error("device-task cut separates a weight page from its consumer");
                op->setAttr("weight_ready_cycle",builder.getI64IntegerAttr(ready-begin+launchCycles));
            }
            if (timeline) op->setAttr("end",builder.getI64IntegerAttr(last+1-begin+launchCycles));
        }
        mlir::PassManager pm(module.getContext());
        pm.addNestedPass<mlir::func::FuncOp>(fc::create_verify_schedule_pass());
        pm.addNestedPass<mlir::func::FuncOp>(fc::create_lower_schedule_to_command_pass());
        if (mlir::failed(pm.run(*task))) throw std::runtime_error("device task "+std::to_string(i)+" lowering failed");
        auto program=fc::target::translate_command_module(*task);
        auto filename="task"+std::to_string(i)+".ftlpu";
        rt::write_binary_program(program,directory/filename);
        if (verify && !rt::compare_logical_issues(program,rt::read_binary_program(directory/filename)).equivalent)
            throw std::runtime_error("device-task issue serialization mismatch");
        images.push_back(llvm::json::Object{{"image",filename},{"schedule_start",int64_t(begin)},
            {"added_launch_cycles",int64_t(launchCycles)},
            {"vxm_commands",[&]() -> int64_t {
                for(const auto& native:program.native_compute_images)
                    if(native.kind==ftlpu::software::runtime::NativeComputeImage::Kind::Vxm)
                        return ftlpu::decode_vxm_program_image(native.words).first.runs.size();
                return 0;
            }()},
            {"weight_page_uses",int64_t(program.weight_page_uses.size())}});
    }
    if (!inputList.empty()) writeDeviceTaskPackage(directory,inputList,cutTiles,starts.size());
    std::error_code ec;
    llvm::raw_fd_ostream out(manifest.string(),ec);
    if (ec) throw std::runtime_error(ec.message());
    out<<llvm::formatv("{0:2}",llvm::json::Value(std::move(images)))<<"\n";
}
