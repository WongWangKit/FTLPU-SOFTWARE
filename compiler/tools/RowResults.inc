// Replay staging with the original producer bytes. This endpoint never
// invokes a device or substitutes a reference result for a missing output.
// Each intermediate is read from disk once, then held through its last
// consumer in the slot selected by the generic lifetime planner.
namespace row_files {
namespace rs = ftlpu::row_stripe;
using Program = ftlpu::compiler::plan::ProjectedAttentionProgram;

using RowSelection = ftlpu::compiler::plan::RowSelection;

// Selection is a statement about required work, never a receipt. Neither
// a selection nor a partial result is published under a full result name.
static void publishSelection(const RowSelection &set,const fs::path &root,const std::string &identity) {
    if(!set.explicitSelection)return;
    llvm::json::Array rows,calls;
    for(const auto &slice:set.stripes)
        rows.push_back(J{{"call",slice.call},{"row",slice.start},{"live",slice.rows},{"offset",slice.offset}});
    for(I i=0;i<I(set.last.size());++i)
        if(set.uses(i))calls.push_back(J{{"call",i},{"last",set.last[i]}});
    J obj{{"format","row-output-selection-v1"},{"identity",identity},{"device_execution",false},
          {"source_rows",set.sourceRows},{"rows",set.rows},{"stripes",std::move(rows)},{"calls",std::move(calls)}};
    text(root/"row_selection.json",llvm::formatv("{0:2}\n",llvm::json::Value(std::move(obj))).str());
}

struct Assembly {
    Arguments &full;
    const Program &program;
    const RowSelection &selection;
    rs::RowSlots slots;
    std::ofstream temporary;
    rs::RowCollector output;
    std::vector<std::string> digests;
    std::vector<std::string> operands;
    std::vector<I> dependencies;
    llvm::json::Array calls;
    I directBytes=0, stagedBytes=0, streams=0;

    Assembly(Arguments &args,const Program &p,I stride,const RowSelection &set)
        : full(args),program(p),selection(set),slots(p.storage.bytes),
          temporary(full.root/"output0.bin.partial",std::ios::binary),
          output(set.rows,stride,temporary),digests(p.tasks.size()) {
        check(temporary.is_open(),"cannot create temporary row output");
    }
    void begin(I index) {
        slots.begin(index);
        operands.clear();
        dependencies.clear();
    }
    void append(const std::vector<char> &bytes) {
        operands.push_back(hashBytes(bytes));
    }
    void whole(I arg) {operands.push_back(full.fileHashes.at(arg));}
    void stripe(I arg,I rows,I begin,I count) {
        append(full.stripeBytes(arg,rows,begin,count));
    }
    const std::vector<char>& load(I source,I bytes) {
        const auto &lifetime=program.tasks.at(source).lifetime;
        check(lifetime.bytes==bytes,"inconsistent row link extent");
        dependencies.push_back(source);
        return slots.load(lifetime.slot,source,bytes);
    }
    void finish(I call,const std::string &kernel,I bytes) {
        const auto &task=program.tasks.at(call);
        const auto path=full.results/std::to_string(call);
        auto rec=receipt(path,call,full.identity,bytes);
        auto args=rec.getArray("logical_sha256"), links=rec.getArray("producers");
        const auto name=std::to_string(call);
        check(rec.getString("kernel")==llvm::StringRef(kernel) &&
              rec.getString("kernel_sha256")==llvm::StringRef(hashFile(full.root/kernel)) &&
              rec.getBoolean("direct_ddr")==false && args && args->size()==operands.size() &&
              links && links->size()==dependencies.size(),"wrong row receipt "+name);
        for(std::size_t i=0;i<operands.size();++i)
            check((*args)[i].getAsString()==llvm::StringRef(operands[i]),"operand mismatch at call "+name);
        I transferred=0;
        for(std::size_t i=0;i<dependencies.size();++i) {
            const auto source=dependencies[i];
            const auto count=program.tasks.at(source).lifetime.bytes;
            auto link=(*links)[i].getAsObject();
            check(link && link->getInteger("call")==source && link->getInteger("bytes")==count &&
                  link->getString("sha256")==llvm::StringRef(digests.at(source)),
                  "source mismatch at call "+name);
            check(count<=std::numeric_limits<I>::max()-transferred,"link size overflow");
            transferred+=count;
        }
        check(rec.getInteger("staged_source_bytes")==transferred &&
              transferred<=std::numeric_limits<I>::max()-stagedBytes,"row staging size mismatch");
        stagedBytes+=transferred;
        const auto file=path/"output0.bin";
        check(fs::is_regular_file(file) && fs::file_size(file)==std::uintmax_t(bytes),
              "output size mismatch at call "+name);
        if(task.kind==Program::Output) {
            auto data=read(file,0,bytes);
            digests[call]=hashBytes(data);
            const auto &stripe=selection.stripes.at(streams);
            check(stripe.call==call && stripe.start==task.row && stripe.rows==task.rows,
                  "unexpected output stripe");
            output.append(stripe.offset,task.rows,task.rows,data);
            ++streams;
        } else {
            const auto &life=task.lifetime;
            check(life.bytes==bytes && bytes<=std::numeric_limits<I>::max()-directBytes,
                  "intermediate byte count overflow");
            std::ifstream input(file,std::ios::binary);
            const auto until=selection.last.at(call);
            check(until>call && until<=life.last,"invalid selected lifetime");
            digests[call]=hashBytes(slots.store(life.slot,bytes,until,input));
            directBytes+=bytes;
        }
        calls.push_back(J{{"call",call},{"output_sha256",digests[call]},{"bytes",bytes},
                          {"slot",task.lifetime.slot},{"last",selection.last.at(call)}});
    }
    void publish() {
        slots.finish(I(program.tasks.size()));
        check(slots.peakBytes()<=program.storage.peak &&
              (selection.explicitSelection || slots.peakBytes()==program.storage.peak) &&
              slots.allocatedBytes()==program.storage.allocated && streams==I(selection.stripes.size()),
              "observed logical lifetimes differ from plan");
        output.finish();
        temporary.close();
        check(bool(temporary),"incomplete row output");
        const auto part=full.root/"output0.bin.partial";
        J report{{"format","logical-row-results-v1"},{"identity",full.identity},
                 {"device_execution",false},{"direct_ddr",false},{"dtype","f32"},
                 {"output_sha256",hashFile(part)},{"rows",selection.rows},{"output_stripes",streams},
                 {"intermediate_bytes_read",directBytes},{"referenced_source_bytes",stagedBytes},
                 {"slots",I(program.storage.bytes.size())},{"peak_live_bytes",slots.peakBytes()},
                 {"logical_storage_bytes",slots.allocatedBytes()},{"calls",std::move(calls)}};
        if(selection.explicitSelection) {
            report["format"]="selected-row-results-v1";
            report["selection_sha256"]=hashFile(full.root/"row_selection.json");
        }
        text(full.root/"assembly.json",llvm::formatv("{0:2}\n",llvm::json::Value(std::move(report))).str());
        fs::rename(part,full.root/(selection.explicitSelection?"selected.bin":"output0.bin"));
    }
};
} // namespace row_files
