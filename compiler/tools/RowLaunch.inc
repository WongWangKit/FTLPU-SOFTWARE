// Contract at the file-runner boundary. Do not let an untrusted input
// list select a file outside the compiler's physical operand directories.
// Paths are for this invocation. Only ordered contents enter the identity.
struct PhysicalRequest {
    using Cache=std::map<fs::path,std::string>;
    std::string image;
    std::vector<std::string> inputs;
    fs::path package,listing;

    PhysicalRequest(fs::path program,fs::path list,Cache &cache)
        : package(std::move(program)),listing(std::move(list)) {
        auto digest=[&](const fs::path &file)->const std::string& {
            auto [it,inserted]=cache.try_emplace(file);
            if(inserted)it->second=row_files::hashFile(file);
            return it->second;
        };
        image=digest(package);
        std::ifstream in(listing);
        check(in.is_open(),"missing physical row bindings");
        for(std::string line;std::getline(in,line);) {
            if(!line.empty() && line.back()=='\r')line.pop_back();
            const auto name="input"+std::to_string(inputs.size())+".bin";
            fs::path path(line);
            if(path.is_relative())path=listing.parent_path()/path;
            path=path.lexically_normal();
            check((path==(listing.parent_path()/name).lexically_normal() ||
                   path==(package.parent_path()/name).lexically_normal()) &&
                  !fs::is_symlink(path) && fs::is_regular_file(path),"invalid physical row input "+name);
            inputs.push_back(digest(path));
        }
        check(in.eof() && !in.bad() && !inputs.empty(),"invalid row input list");
    }

    std::string fingerprint() const {
        std::string bytes=image;
        for(auto &s:inputs)bytes+=s;
        return row_files::hashBytes(std::vector<char>(bytes.begin(),bytes.end()));
    }
    void publish(const fs::path &root,I index,I count,I bytes,const std::string &identity,
                 const row_files::MacWork &work) const {
        check(work.rows>0 && work.inner>0 && work.columns>0 && work.products>0,"invalid logical MAC factors");
        check(index>=0 && index<count && bytes>0,"row call extent");
        Array operands;
        for(auto &s:inputs)operands.push_back(s);
        record(root/"row_launch.json",Json{{"format","row-launch-v1"},{"call",index},
               {"calls",count},{"identity",identity},{"package",package.string()},
               {"inputs",listing.string()},{"package_sha256",image},{"physical_sha256",std::move(operands)},
               {"request_sha256",fingerprint()},{"output_bytes",bytes},{"device_execution",false},
               {"logical_mac_factors",Array{work.rows,work.inner,work.columns,work.products}},
               {"terminal_output",work.terminal},
               {"direct_ddr",false}});
    }
};

// Publish a completed dispatch set only after every independent call
// has a bound package. The list never contains a shell command.
static void finishBatch(const fs::path &root,const row_files::Request &req,
                        const std::string &identity,I unique,I referenced,bool session=false) {
    if(req.count==1)return;
    Array requests;
    for(I i=req.call;i<req.call+req.count;++i) {
        auto name=std::to_string(i)+"/row_launch.json";
        requests.push_back(Json{{"call",i},{"file",name},{"sha256",row_files::hashFile(root/name)}});
    }
    Json batch{{"format","row-batch-v1"},{"first",req.call},
            {"count",req.count},{"identity",identity},{"intermediate_bytes_read",unique},
            {"referenced_source_bytes",referenced},{"requests",std::move(requests)},
            {"direct_ddr",false},{"device_execution",false}};
    if(session) {
        // One linked package replaces these launches. Their receipts
        // still identify individual logical inputs and public results.
        batch["format"]="row-session-batch-v1";
        batch["session"]="session/row_session.json";
        batch["session_sha256"]=row_files::hashFile(root/"session/row_session.json");
    }
    record(root/"row_batch.json",std::move(batch));
}

static std::string stripePolicy(const Args &args) {
    return std::to_string(int(args.mxm_execution_policy))+"|"+args.sxm_architecture+"|"+
           std::to_string(int(args.icu_compression))+"|"+std::to_string(int(args.ffn_schedule))+"|"+
           std::to_string(int(args.explicit_ffn_schedule))+"|"+std::to_string(args.weight_bank)+"|"+
           std::to_string(int(args.common_barrier))+"|"+args.projection_paging;
}
