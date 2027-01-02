// Logical ABI materialization for an explicitly requested task. Never infer
// task identity just from the file length. A receipt records the shape, input
// bundle, program and producer. Device execution is verified independently.
namespace row_files {
namespace fs=std::filesystem;
using I=std::int64_t;
using Image=ftlpu::compiler::plan::RowImage;
using J=llvm::json::Object;

// Useful MACs are the product of these logical extents. Keep the factors
// separate: a successful binding must not depend on a 64-bit FLOP counter.
// Equal products can be counted together even if K and N are transposed.
struct MacWork { I rows,inner,columns,products; bool terminal; };

static void check(bool ok,const std::string &reason) {
    if (!ok) throw std::runtime_error("row inputs: "+reason);
}
static std::string hashFile(const fs::path &path) {
    std::ifstream f(path,std::ios::binary);
    check(f.is_open(),"cannot read "+path.string());
    std::vector<char> buffer(1<<18);
    llvm::SHA256 hash;
    while(f.read(buffer.data(),buffer.size()) || f.gcount())
        hash.update(llvm::StringRef(buffer.data(),size_t(f.gcount())));
    check(f.eof()&&!f.bad(),"failed reading "+path.string());
    const auto d=hash.final();
    return llvm::toHex(llvm::ArrayRef<std::uint8_t>(d.data(),d.size()),true);
}
static void text(const fs::path &p,llvm::StringRef data) {
    std::ofstream f(p,std::ios::binary);
    f.write(data.data(),data.size());
    f.close();
    check(bool(f),"cannot write "+p.string());
}
static std::vector<char> read(const fs::path &p,I offset,I count) {
    check(offset>=0 && count>0 && std::uintmax_t(offset)<=fs::file_size(p) &&
          std::uintmax_t(count)<=fs::file_size(p)-offset,"range outside "+p.string());
    std::ifstream f(p,std::ios::binary);
    std::vector<char> buf(static_cast<size_t>(count));
    f.seekg(offset);
    f.read(buf.data(),count);
    check(bool(f),"truncated "+p.string());
    return buf;
}

static std::string hashBytes(const std::vector<char> &data) {
    llvm::SHA256 hash;
    hash.update(llvm::StringRef(data.data(),data.size()));
    const auto d=hash.final();
    return llvm::toHex(llvm::ArrayRef<std::uint8_t>(d.data(),d.size()),true);
}

struct Request {
    I call=-1, count=1;
    fs::path manifest,results,kernel,target;
    bool assemble=false;
    std::vector<I> outputStarts;
    bool selection() const {return !outputStarts.empty();}
    bool collect() const {return assemble || selection();}
    std::string expectedIdentity,expectedProgram;
};

static J receipt(const fs::path &path,I source,const std::string &identity,I bytes) {
    auto receipt=path/"binding.json";
    check(fs::is_regular_file(receipt) && fs::file_size(receipt)<(1u<<20),
          "invalid producer receipt "+receipt.string());
    auto data=read(receipt,0,I(fs::file_size(receipt)));
    auto parsed=llvm::json::parse(llvm::StringRef(data.data(),data.size()));
    if(!parsed)throw std::runtime_error("unable to parse row receipt: "+llvm::toString(parsed.takeError()));
    auto o=parsed->getAsObject();
    check(o && o->getString("format")==llvm::StringRef("logical-row-inputs-v1") &&
          o->getInteger("call")==source && o->getString("identity")==llvm::StringRef(identity) &&
          o->getInteger("output_bytes")==bytes,"mismatched producer "+std::to_string(source));
    return std::move(*o);
}

struct Arguments {
    std::vector<fs::path> files,local;
    std::vector<std::string> fileHashes;
    fs::path root,results;
    std::string identity;
    // A batch is one host snapshot of independent consumers. Hold
    // immutable producer bytes only until its final binding is made.
    struct Held {
        std::vector<char> bytes;
        std::string digest;
    };
    std::map<I,Held> held;
    Held single;
    I importedBytes=0, uniqueBytes=0, totalBytes=0, limit=0;
    llvm::json::Array sources;
    Arguments(mlir::func::FuncOp fn,const Request &req,const fs::path &directory)
        :root(fs::absolute(directory)),results(req.results) {
        std::ifstream list(req.manifest);
        check(list.is_open(),"missing full logical input list");
        identity=hashFile(req.kernel)+hashFile(req.target)+hashFile(root/"program.json");
        std::string line;
        while(std::getline(list,line)) {
            if(!line.empty() && line.back()=='\r')line.pop_back();
            if(line.empty())continue;
            check(files.size()<fn.getNumArguments(),"too many full inputs");
            auto file=fs::absolute(req.manifest).parent_path()/line;
            auto t=llvm::dyn_cast<mlir::RankedTensorType>(fn.getArgument(files.size()).getType());
            check(t && t.hasStaticShape() && t.getElementType().isIntOrFloat() &&
                  t.getElementTypeBitWidth()%8==0,"requires byte addressable full input");
            auto bytes=Image::checkedBytes(t.getNumElements(),t.getElementTypeBitWidth()/8);
            check(fs::is_regular_file(file) && fs::file_size(file)==std::uintmax_t(bytes),
                  "full input extent "+file.string());
            files.push_back(file);
            fileHashes.push_back(hashFile(file));
            identity+=fileHashes.back();
        }
        check(!list.bad() && files.size()==fn.getNumArguments(),"incorrect argument count");
    }
    void append(const std::vector<char> &bytes) {
        auto f=root/("logical"+std::to_string(local.size())+".bin");
        text(f,llvm::StringRef(bytes.data(),bytes.size()));
        local.push_back(f);
    }
    void whole(I arg) { local.push_back(files.at(arg)); }
    std::vector<char> stripeBytes(I arg,I rows,I begin,I count) const {
        auto path=files.at(arg);
        auto bytes=I(fs::file_size(path));
        check(rows>0 && bytes%rows==0 && count>0 && count<=rows &&
              begin>=0 && begin<=rows-count,"invalid full input stripe");
        auto stride=bytes/rows;
        return read(path,begin*stride,count*stride);
    }
    void stripe(I arg,I rows,I begin,I count) {
        append(stripeBytes(arg,rows,begin,count));
    }
    void begin(const fs::path &directory) {
        root=directory;
        local.clear();
        importedBytes=0;
        sources=llvm::json::Array{};
    }
    const std::vector<char>& load(I source,I bytes) {
        check(!results.empty(),"--row-results required for a consumer");
        check(bytes>0 && totalBytes<=std::numeric_limits<I>::max()-bytes,"input byte overflow");
        Held &data=limit?held[source]:single;
        if(!limit || data.bytes.empty()) {
            check(!limit || bytes<=limit-uniqueBytes,"live producer budget exceeded");
            auto path=results/std::to_string(source);
            (void)receipt(path,source,identity,bytes);
            auto image=path/"output0.bin";
            check(fs::is_regular_file(image) && fs::file_size(image)==std::uintmax_t(bytes),
                  "producer size mismatch "+image.string());
            data.bytes=read(image,0,bytes);
            data.digest=hashBytes(data.bytes);
            uniqueBytes+=bytes;
        }
        check(I(data.bytes.size())==bytes,"producer changed extent");
        sources.push_back(J{{"call",source},{"bytes",bytes},{"sha256",data.digest}});
        importedBytes+=bytes;
        totalBytes+=bytes;
        return data.bytes;
    }
    void finish(I call,const std::string &kernel,I outputBytes) {
        llvm::json::Array hashes;
        std::string inputs;
        for(const auto &path:local) {
            check(path.string().find_first_of("\r\n")==std::string::npos,"newline in input path");
            inputs+=path.string()+"\n";
            hashes.push_back(hashFile(path));
        }
        text(root/"inputs.txt",inputs);
        J record{{"format","logical-row-inputs-v1"},{"call",call},{"identity",identity},
            {"kernel",kernel},{"kernel_sha256",hashFile(root/kernel)},{"output_bytes",outputBytes},
            {"logical_sha256",std::move(hashes)},{"producers",std::move(sources)},
            {"staged_source_bytes",importedBytes},{"direct_ddr",false}};
        text(root/"binding.json",llvm::formatv("{0:2}\n",llvm::json::Value(std::move(record))).str());
    }
};
} // namespace row_files
