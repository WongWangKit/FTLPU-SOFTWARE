// A verified context image is independent of the head and the values of
// its Q/K/V. Only cache it for a fully covered, byte-exact argument map.
// Constants are never inferred from positions in the physical input list.
namespace images {
using View=ftlpu::row_stripe::RowView;
using Buffers=std::array<std::vector<char>,3>;

static std::string inputName(I i) {return "input"+std::to_string(i)+".bin";}
static void copy(const fs::path &src,const fs::path &dst) {
    check(fs::copy_file(src,dst),"cannot copy "+src.string());
}

static bool complete(const Json &graph, I rows,I keys,I width) {
    auto list=graph.getArray("input_sources");
    if(!list || list->empty() || width<=0 || width>65536 || rows<=0 ||
       rows>65536 || keys<rows || keys>(I(1)<<31))return false;
    std::array<std::map<I,I>,3> spans;
    I id=0;
    for(const auto &v:*list) {
        const auto *b=v.getAsObject();
        if(!b || b->getInteger("binding_index")!=id++ || b->get("panel_sources"))return false;
        auto arg=b->getInteger("logical_argument").value_or(-1);
        auto s=b->getArray("shape");
        // Constant input slots cannot be aliases for an omitted client
        // operand. Require a whole typed literal with the expected byte size.
        if(arg>=100000) {
            if(b->getBoolean("source_contiguous")!=true || b->getInteger("source_offset")!=0 ||
               b->get("column_view") || !s || s->size()!=2 ||
               (b->getString("dtype")!=llvm::StringRef("bf16") &&
                b->getString("dtype")!=llvm::StringRef("f32")))return false;
            for(auto &dimension:*s) {
                auto d=dimension.getAsInteger().value_or(0);
                if(d<=0 || d>65536)return false;
            }
            continue;
        }
        auto contiguous=b->getBoolean("source_contiguous");
        if(arg<0 || arg>=3 || !contiguous || !s || s->size()!=2 ||
           b->getString("dtype")!=llvm::StringRef("bf16"))return false;
        const auto off=b->getInteger("source_offset").value_or(-1);
        const auto n=(*s)[0].getAsInteger().value_or(-1);
        const auto pitch=(*s)[1].getAsInteger().value_or(-1);
        if(n<1 || pitch<width || pitch>65536 || off<0 || off%width ||
           !View{off,width}.contains(n,width,(arg?keys:rows)*width))return false;
        if(*contiguous) {
            if(pitch!=width || b->get("column_view"))return false;
        } else {
            // Only an explicit one-step zero-extended column view is
            // admissible. Reject gathers, permutations and additional views.
            auto view=ftlpu::row_stripe::columnView(off,width,0,pitch);
            if(pitch<=width || b->getString("column_view")!=llvm::StringRef(view))return false;
        }
        if(!spans[arg].emplace(off/width,n).second)return false;
    }
    for(I a=0;a<3;++a) {
        I cursor=0;
        for(auto [begin,length]:spans[a]) {
            if(begin!=cursor)return false;
            cursor+=length;
        }
        if(cursor!=(a?keys:rows))return false;
    }
    return true;
}

static std::vector<char> pack(const Json &b,const Buffers &logical,I width) {
    auto *shape=b.getArray("shape");
    const I rows=*(*shape)[0].getAsInteger(),pitch=*(*shape)[1].getAsInteger();
    auto &src=logical.at(*b.getInteger("logical_argument"));
    std::vector<char> data(size_t(row_files::Image::checkedBytes(rows,2*pitch)),0);
    ftlpu::row_stripe::copyRows(src,{*b.getInteger("source_offset"),width},data,{0,pitch},rows,width,2);
    return data;
}

static void exportOne(const Trial &t,I rows,I keys,I width,const fs::path &archive,Array &index) {
    auto graph=document(t.dir/"graph_plan.json");
    auto *plan=graph.getAsObject();
    if(!plan || !complete(*plan,rows,keys,width))return;
    const auto dest=archive/("q"+std::to_string(rows));
    check(fs::create_directories(dest),"need a new template path");
    Json hashes;
    for(auto name:{"task0.ftlpu","model.ftlpum","tasks.json"}) {
        images::copy(t.dir/name,dest/name);
        hashes[name]=row_files::hashFile(dest/name);
    }
    auto *sources=plan->getArray("input_sources");
    for(auto &v:*sources) {
        auto &b=*v.getAsObject();
        const auto name=inputName(*b.getInteger("binding_index"));
        if(*b.getInteger("logical_argument")>=100000) {
            images::copy(t.dir/name,dest/name);
            hashes[name]=row_files::hashFile(dest/name);
        } else {
            const auto *shape=b.getArray("shape");
            check(fs::file_size(t.dir/name)==std::uintmax_t(row_files::Image::checkedBytes(
                      *(*shape)[0].getAsInteger(),2*(*(*shape)[1].getAsInteger()))),
                  "physical context input extent");
        }
    }
    // No shape-probe Q, K or V are copied into a deployable directory.
    record(dest/"bindings.json",Json{{"hashes",std::move(hashes)},{"input_sources",std::move(*sources)}});
    index.push_back(Json{{"rows",rows},{"kernel_sha256",row_files::hashFile(t.dir/"kernel.mlir")},
        {"bindings_sha256",row_files::hashFile(dest/"bindings.json")}});
}

static bool bind(const Json &saved,const Json &binding,const fs::path &archive,
                 const fs::path &file,const fs::path &dest,I keys,I width,
                 const std::array<fs::path,3> *operands=nullptr) {
    auto *templates=saved.getArray("context_templates");
    if(!templates || templates->empty())return false;
    // The typed procedure, including the full key axis, is hashed.
    // tiles.json is a human-readable report and is never a binding authority.
    // Both extents come from the verified, hash-checked typed program.
    // A batched request owns a single procedure for all its child directories.
    const auto kernel=binding.getString("kernel_sha256");
    const I bytes=binding.getInteger("output_bytes").value_or(-1);
    check(keys>0 && keys<=(I(1)<<31) && bytes>0 && width>0 && width<=65536 &&
          bytes%(2*width)==0 && kernel,"invalid context binding");
    const I rows=bytes/(2*width);
    const Json *variant=nullptr;
    for(auto &t:*templates) {
        auto *v=t.getAsObject();
        if(v && v->getInteger("rows")==rows) {
            check(!variant && v->getString("kernel_sha256")==kernel,"ambiguous context template");
            variant=v;
        }
    }
    if(!variant)return false;
    const auto dir=archive/("q"+std::to_string(rows));
    check(variant->getString("bindings_sha256")==llvm::StringRef(row_files::hashFile(dir/"bindings.json")),
          "context descriptor changed");
    auto graph=document(dir/"bindings.json");
    const auto *plan=graph.getAsObject();
    check(plan && complete(*plan,rows,keys,width),"incomplete context bindings");
    const auto *hashes=plan->getObject("hashes");
    const auto *sources=plan->getArray("input_sources");
    auto verified=[&](const std::string &name) {
        check(hashes && hashes->getString(name)==llvm::StringRef(row_files::hashFile(dir/name)),
              "template file changed: "+name);
    };
    for(auto name:{"task0.ftlpu","model.ftlpum","tasks.json"})verified(name);
    verifyImage(saved,binding,dir);
    namespace rt=ftlpu::software::runtime;
    const auto physical=rt::read_binary_program(dir/"task0.ftlpu");
    std::set<I> declared;
    for(const auto &slot:physical.bindings) {
        if(slot.access!=rt::BindingAccess::Input)continue;
        check(!slot.paged_weight && slot.index<sources->size() && declared.insert(slot.index).second,
              "unexpected context input slot");
        const auto &b=*(*sources)[slot.index].getAsObject();
        const auto &shape=*b.getArray("shape");
        const I m=*shape[0].getAsInteger(),n=*shape[1].getAsInteger();
        const bool narrow=b.getString("dtype")==llvm::StringRef("bf16");
        const auto bytes=std::uint64_t(m)*n*(narrow?2:4);
        check(slot.byte_size==bytes &&
              slot.element_type==(narrow?rt::BindingElementType::BF16:rt::BindingElementType::F32),
              "invalid context slot "+std::to_string(slot.index));
        if(*b.getInteger("logical_argument")>=100000) {
            auto name=inputName(slot.index);
            verified(name);
            check(fs::file_size(dir/name)==bytes,"constant context slot size changed");
        }
    }
    check(declared.size()==sources->size(),"context input slot count changed");
    Buffers logical;
    auto *digests=binding.getArray("logical_sha256");
    check(digests && digests->size()==3,"requires complete Q/K/V");
    for(I a=0;a<3;++a) {
        auto input=operands?operands->at(a):file/("logical"+std::to_string(a)+".bin");
        const I count=row_files::Image::checkedBytes(a?keys:rows,2*width);
        check(fs::file_size(input)==std::uintmax_t(count) &&
              (*digests)[a].getAsString()==llvm::StringRef(row_files::hashFile(input)),
              "logical tensor changed during binding");
        logical[a]=row_files::read(input,0,count);
    }
    std::string list;
    for(auto &v:*sources) {
        auto &b=*v.getAsObject();
        auto name=inputName(*b.getInteger("binding_index"));
        auto path=dest/name;
        if(*b.getInteger("logical_argument")>=100000)images::copy(dir/name,path);
        else {
            auto data=pack(b,logical,width);
            row_files::text(path,llvm::StringRef(data.data(),data.size()));
        }
        list+=path.string()+"\n";
    }
    row_files::text(dest/"inputs.txt",list);
    for(auto name:{"task0.ftlpu","tasks.json","model.ftlpum"})images::copy(dir/name,dest/name);
    return true;
}
} // namespace images
