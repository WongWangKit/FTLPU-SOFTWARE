// Join only already-bound, independent calls of a shared row procedure.
// The package carries terminal results separately. Private activations,
// failed residency proofs and changed placements always keep their uploads.
static int linkRowSession(const Json& saved,const fs::path& archive,const fs::path& list,
                          const fs::path& out) {
    namespace hold=ftlpu::compiler::target::row_residency;
    namespace rt=ftlpu::software::runtime;
    const auto root=archive.parent_path()/"program";
    check(saved.getString("program_sha256")==llvm::StringRef(row_files::hashFile(root/"program.json")),
          "row session program changed");
    auto layout=document(root/"program.json");
    const auto *program=layout.getAsObject();
    check(program && program->getArray("calls") && saved.getArray("context_templates"),
          "row session needs reusable procedures");
    const I keys=program->getInteger("rows").value_or(-1);
    const I width=program->getInteger("width").value_or(-1);
    check(width>0 && width<=65536 && keys>0 && keys<=(I(1)<<31),"invalid row session shape");
    std::ifstream listing(list);
    check(listing.is_open(),"missing row session list");
    std::vector<hold::BoundImage> imagesToLink;
    std::vector<fs::path> dirs;
    std::array<std::string,2> invariant;
    Array calls;
    std::set<fs::path> chosen;
    std::optional<bool> separate;
    I head=-1,previous=-1;
    for (std::string line;std::getline(listing,line);) {
        if (!line.empty() && line.back()=='\r') line.pop_back();
        check(!line.empty() && imagesToLink.size()<64,"invalid session batch size");
        const auto child=fs::canonical(fs::absolute(list).parent_path()/line);
        check(chosen.insert(child).second,"repeated row session call");
        bool independent=fs::exists(child/"standalone.json");
        if (!separate) separate=independent;
        check(*separate==independent && independent!=fs::exists(child/"binding.json"),
              "do not mix layer and standalone results");
        const auto recordFile=child/(independent?"standalone.json":"binding.json");
        auto info=document(recordFile);
        const auto *binding=info.getAsObject();
        check(binding && binding->getBoolean("direct_ddr")==false && binding->getString("format")==
              (independent?llvm::StringRef("standalone-context-v1"):llvm::StringRef("logical-row-inputs-v1")),
              "expected a bound row call");
        const auto kernel=binding->getString("kernel_sha256");
        I bytes=binding->getInteger("output_bytes").value_or(0);
        check(kernel && bytes>0 && bytes%(2*width)==0,"bad session result extent");
        const I rows=bytes/(2*width);
        const auto *args=binding->getArray("logical_sha256");
        check(args && args->size()==3,"expected complete context operands");
        for (I arg=1;arg<3;++arg) {
            auto digest=(*args)[arg].getAsString();
            check(digest && digest->size()==64,"invalid session operand");
            if (dirs.empty()) invariant[arg-1]=digest->str();
            check(*digest==invariant[arg-1],"row session requires identical key and value domains");
        }
        const auto dir=independent?child:child/"device";
        I index=binding->getInteger("call").value_or(-1);
        if (!independent) {
            auto *tasks=program->getArray("calls");
            check(index>previous && index<I(tasks->size()) && saved.getString("identity") &&
                  binding->getString("identity")==saved.getString("identity"),
                  "row session call order or identity changed");
            auto task=(*tasks)[index].getAsObject();
            check(task && task->getInteger("head").value_or(-1)>=0 &&
                  task->getString("kind")==llvm::StringRef("context") &&
                  task->getInteger("live")==rows && task->getString("kernel")==binding->getString("kernel"),
                  "unexpected row session producer");
            if (head<0) head=*task->getInteger("head");
            check(head==task->getInteger("head"),"row session cannot cross heads");
            previous=index;
        } else check(index==-1,"unexpected standalone call index");
        const auto base=archive/("q"+std::to_string(rows));
        const auto descriptor=row_files::hashFile(base/"bindings.json");
        I count=0;
        for (const auto& t:*saved.getArray("context_templates")) {
            auto obj=t.getAsObject();
            if (!obj || obj->getInteger("rows")!=rows) continue;
            check(obj->getString("kernel_sha256")==kernel &&
                  obj->getString("bindings_sha256")==llvm::StringRef(descriptor),
                  "session template changed");
            ++count;
        }
        check(count==1,"ambiguous session template");
        auto source=document(base/"bindings.json");
        auto graph=source.getAsObject();
        check(graph && images::complete(*graph,rows,keys,width),"incomplete session map");
        verifyImage(saved,*binding,base);
        for (auto name:{"task0.ftlpu","model.ftlpum"})
            check(row_files::hashFile(dir/name)==row_files::hashFile(base/name),
                  "session image differs from its template");
        auto image=rt::read_binary_program(base/"task0.ftlpu");
        auto& map=*graph->getArray("input_sources");
        std::map<std::uint32_t,hold::Input> operands;
        PhysicalRequest::Cache cache;
        PhysicalRequest physical(dir/"model.ftlpum",dir/"inputs.txt",cache);
        check(physical.inputs.size()==map.size(),"session input count");
        if (independent) {
            check(binding->getString("request_sha256")==llvm::StringRef(physical.fingerprint()),
                  "session needs sealed standalone bindings");
        } else {
            auto proof=document(child/"row_launch.json");
            auto replay=document(dir/"row_replay.json");
            auto launch=proof.getAsObject(),receipt=replay.getAsObject();
            check(launch && receipt && launch->getInteger("call")==index &&
                  launch->getString("identity")==saved.getString("identity") &&
                  launch->getString("request_sha256")==llvm::StringRef(physical.fingerprint()) &&
                  receipt->getString("binding_sha256")==llvm::StringRef(row_files::hashFile(recordFile)) &&
                  receipt->getString("program_sha256")==saved.getString("program_sha256"),
                  "session row launch changed");
        }
        // A template supplies the complete operand order and extent.
        // The view identity uses the logical argument and affine offset.
        // We never infer sharing from equal data in unrelated slots.
        for (const auto& b:image.bindings) {
            if (b.access==rt::BindingAccess::Output) {
                check(b.byte_size==std::uint64_t(bytes),"wrong row output size");
                continue;
            }
            if (b.access!=rt::BindingAccess::Input) continue;
            const auto file=dir/images::inputName(b.index);
            check(b.index<map.size() && fs::file_size(file)==b.byte_size &&
                  !fs::is_symlink(file) && row_files::hashFile(file)==physical.inputs.at(b.index),
                  "stale row session input");
            const auto& slot=*map[b.index].getAsObject();
            const I arg=*slot.getInteger("logical_argument");
            std::string view;
            if (arg==1 || arg==2)
                view=std::to_string(arg)+"@"+std::to_string(*slot.getInteger("source_offset"));
            operands.emplace(b.index,hold::Input{view,physical.inputs.at(b.index)});
        }
        calls.push_back(Json{{"call",index},{"rows",rows},{"image",row_files::hashFile(base/"task0.ftlpu")},
                             {"request_sha256",physical.fingerprint()},
                             {"receipt_sha256",row_files::hashFile(recordFile)}});
        imagesToLink.push_back({std::move(image),std::move(operands)});
        dirs.push_back(dir);
    }
    check(listing.eof() && !listing.bad() && dirs.size()>=2,"expected multiple row launches");
    auto linked=hold::join(std::move(imagesToLink));
    Array aliases,uploads;
    I kept=0;
    for (auto& edge:linked.reuses) {
        check(edge.bytes<=std::uint64_t(INT64_MAX-kept),"session size overflow");
        kept+=edge.bytes;
        aliases.push_back(Json{{"to",I(edge.to)},{"from_binding",I(edge.fromBinding)},
                               {"to_binding",I(edge.toBinding)},{"bytes",I(edge.bytes)}});
    }
    check(!fs::exists(out) && fs::create_directories(out),"choose a new session directory");
    std::string paths="@row-session-v1\n";
    for (auto& u:linked.uploads) {
        auto file=dirs.at(u.image)/images::inputName(u.binding);
        paths+=file.string()+"\n";
        uploads.push_back(Json{{"image",I(u.image)},{"binding",I(u.binding)},
                               {"sha256",row_files::hashFile(file)}});
    }
    rt::write_model_package(linked.package,out/"model.ftlpum");
    row_files::text(out/"inputs.txt",paths);
    record(out/"row_session.json",Json{{"format","row-session-v1"},{"calls",std::move(calls)},
           {"standalone",*separate},{"head",head},{"uploads",std::move(uploads)},
           {"reuses",std::move(aliases)},{"retained_logical_bytes",kept},
           {"device_execution",false},{"direct_ddr",false},
           {"package_sha256",row_files::hashFile(out/"model.ftlpum")}});
    return 0;
}
