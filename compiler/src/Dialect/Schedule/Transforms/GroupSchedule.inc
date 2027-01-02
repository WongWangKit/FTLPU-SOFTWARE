// Run after graph-wide fusion and before Schedule verification. All MEM
// domains still belong to Stream's original physical slices and banks.
void placeIndependentGroups() {
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
    using namespace fc::schedule;
    using Op=mlir::Operation*;
    std::map<I,Op> frames;
    std::vector<Op> memory;
    groups::Calendar calendar;
    bool hasCandidate=false;
    for (auto &op:s.function.front()) {
        if (llvm::isa<NativeVxmFramesOp>(op)) {
            if (!frames.emplace(integer(&op,"cycle"),&op).second)
                throw std::runtime_error("duplicate VXM command edge");
            hasCandidate|=op.hasAttr("ftlpu.column_program");
        }
    }
    if (!hasCandidate) return;
    for (auto [cycle,op]:frames) {
        auto attr=op->getAttrOfType<mlir::DenseI32ArrayAttr>("ftlpu.column_program");
        if (!attr || integer(op,"frames")!=1)
            throw std::runtime_error("NVX3 requires homogeneous pipelined frames");
        auto arr=attr.asArrayRef();
        auto image=ftlpu::decode_vxm_candidate(std::vector<uint32_t>(arr.begin(),arr.end()));
        if (image.second!=1 || image.first.runs.size()!=1 || image.first.runs.front().start ||
            image.first.runs.front().per_token) throw std::runtime_error("invalid VXM candidate");
        calendar.frames.push_back({cycle,image.first.runs.front().command});
    }
    for (auto &op:s.function.front()) if (auto m=llvm::dyn_cast<MemTransferOp>(op)) {
        using E=fc::target::StreamEndpoint;
        using D=fc::target::StreamDirection;
        const bool read=m.getOpcode()=="read";
        auto hop=read?s.target.transport_latency(E::Mem,E::VxmInput,D::West,m.getSlice()):
                      s.target.transport_latency(E::VxmResult,E::Mem,D::East,m.getSlice());
        if (!hop) throw std::runtime_error("NVX3 unknown MEM transport");
        I duration=1+(m.getRepeatCount()-1)*m.getRepeatInterval()+
            (m.getGroupCount().value_or(1)-1)*m.getGroupInterval().value_or(1)+
            (m.getWaveCount().value_or(1)-1)*m.getWaveInterval().value_or(1);
        memory.push_back(&op);
        calendar.mem.push_back({I(m.getCycle()),duration,unsigned(m.getHemisphere()),
            unsigned(m.getSlice()),unsigned(m.getBank().value_or(0)),unsigned(m.getPackedStream()),read,
            I(*hop),m.getDelay3().value_or(false)});
    }
    // A forwarded transpose has no MEM output and no reload. Bind its
    // two inward bytes at the actual SXM return edge, including the tail
    // of a partial word. Ordinary FIFO captures remain MEM domains.
    if (!reductionFifoRows.empty()) {
        const auto word=s.target.memory().bytes_per_word;
        const auto latency=ftlpu::sxm_fifo::first_output_cycle(word,s.target.throughput().tile_rows);
        const auto hop=s.target.transport_latency(fc::target::StreamEndpoint::SxmResult,
            fc::target::StreamEndpoint::VxmInput,fc::target::StreamDirection::West,0);
        if (!hop) throw std::invalid_argument("NVX3 missing FIFO return route");
        for (auto [op,rows]:reductionFifoRows) {
            auto fifo=llvm::cast<SxmOp>(op);
            const auto dst=fifo.getDestinationStreams();
            if (fifo.getOpcode()!="transpose" || dst.size()!=2)
                throw std::invalid_argument("NVX3 malformed FIFO return");
            for (auto stream:dst)
                calendar.fifoInput(fifo.getHemisphere(),llvm::cast<mlir::IntegerAttr>(stream).getInt(),
                                   integer(op,"cycle")+latency+*hop,rows,word);
        }
    }
    calendar.schedule();
    ftlpu::VxmProgram program;
    unsigned j=0;
    for (auto [cycle,op]:frames) {
        const auto &f=calendar.frames[j++];
        if (!f.duration) { op->erase(); continue; }
        auto words=ftlpu::encode_vxm_program_image({{{0,f.cmd,false}}});
        op->removeAttr("ftlpu.column_program");
        op->setAttr("ftlpu.group_program",s.b.getDenseI32ArrayAttr(
            llvm::SmallVector<int32_t>(words.begin(),words.end())));
        s.set(op,"cycle",f.start);
        s.set(op,"frame_interval",f.duration);
        program.runs.push_back({uint32_t(f.start),f.cmd,false});
    }
    ftlpu::validate_vxm_program(program);
    for (unsigned i=0;i<memory.size();++i)
        if (calendar.mem[i].owner) {
            s.set(memory[i],"cycle",calendar.mem[i].at);
            s.set(memory[i],"packed_stream",calendar.mem[i].stream);
        }
    (*s.module)->setAttr("ftlpu.vxm_isa",s.b.getStringAttr("NVX3"));
#endif
}
