class Scheduler {
public:
  mlir::MLIRContext &context;
  const fc::target::LPUTargetModel &target;
  mlir::OpBuilder b;
  mlir::OwningOpRef<mlir::ModuleOp> module;
  mlir::func::FuncOp function;
  mlir::Location loc;
  mlir::DictionaryAttr maskPlacement;
  I cursor = 64, internal = 1000, bridges = 0, period, group;
  std::set<I> concurrentTransportStreams;
  bool deferTransportDrains = false, pendingTransportDrain = false;
  llvm::json::Array transportDomains;
  // A complete passive transfer is an independently schedulable SRAM-to-SRAM
  // region. Keep all its byte planes and the matching SR write in lockstep.
  struct TransferRegion {
    mlir::Operation *first,*last;
    size_t report;
  };
  std::vector<TransferRegion> transferRegions;
  std::string transportPhase = "initialization";
  llvm::StringRef selectedScalarPack;
  bool gatherScalarColumns=false;
  bool pairedBroadcast=false;
  std::string transportReason = "initialization_layout";
  bool consumerMulticast = false;
  bool independentTapStreams = false;
  I linkerScratchSlice() const { return fc::planar_graph_scratch_slice(target); }
  bool planarTransport() const {
    const auto wide=(*module)->getAttrOfType<mlir::BoolAttr>("ftlpu.sxm_wide");
    return wide && wide.getValue();
  }
  std::function<mlir::DictionaryAttr(mlir::DictionaryAttr,
      llvm::ArrayRef<mlir::DictionaryAttr>)> requestTransportBuffer;
  mlir::DictionaryAttr transportBuffer(mlir::DictionaryAttr preferred,
      llvm::ArrayRef<mlir::DictionaryAttr> protectedBuffers) {
    if (requestTransportBuffer) return requestTransportBuffer(preferred,protectedBuffers);
    return preferred;
  }
  Scheduler(mlir::MLIRContext &c, const fc::target::LPUTargetModel &t)
      : context(c), target(t), b(&c), loc(b.getUnknownLoc()) {
    period = target.memory().bytes_per_word /
             target.throughput().mem_read_bytes_per_cycle;
    group = target.streams().mem_slices_per_register_group;
    module = mlir::ModuleOp::create(loc);
    (*module)->setAttr("ftlpu.target", target.to_attribute(&context));
    function = mlir::func::FuncOp::create(
        loc, "resident",
        b.getFunctionType(
            {mlir::RankedTensorType::get({1, 32}, b.getF32Type())}, {}));
    module->push_back(function);
    b.setInsertionPointToEnd(function.addEntryBlock());
  }
  mlir::Attribute attr(const llvm::json::Value &v) {
    if (auto n = v.getAsInteger())
      return b.getI64IntegerAttr(*n);
    if (auto n = v.getAsBoolean())
      return b.getBoolAttr(*n);
    if (auto n = v.getAsNumber())
      return b.getF32FloatAttr(*n);
    if (auto s = v.getAsString())
      return b.getStringAttr(*s);
    if (auto a = v.getAsArray()) {
      llvm::SmallVector<mlir::Attribute> attrs;
      for (auto &x : *a)
        attrs.push_back(attr(x));
      return b.getArrayAttr(attrs);
    }
    throw std::runtime_error("unsupported schedule attribute");
  }
  mlir::DictionaryAttr dict(const J &j) {
    mlir::NamedAttrList a;
    for (auto &kv : j)
      a.set(kv.first,
            llvm::StringRef(kv.first).ends_with("immediate")
                ? mlir::Attribute(b.getF32FloatAttr(*kv.second.getAsNumber()))
                : attr(kv.second));
    return a.getDictionary(&context);
  }
  mlir::DictionaryAttr change(mlir::DictionaryAttr p, const J &j) {
    mlir::NamedAttrList a(p);
    for (auto &kv : j)
      a.set(kv.first, attr(kv.second));
    return a.getDictionary(&context);
  }
  llvm::json::Array array(const V &v) {
    llvm::json::Array a;
    for (I x : v)
      a.push_back(x);
    return a;
  }
  mlir::DictionaryAttr placement(std::string kind, V ids, std::string h, I bank,
                                 I row, I count = 0) {
    return dict(J{{"kind", kind},
                  {"slices", array(ids)},
                  {"hemisphere", h},
                  {"bank", bank},
                  {"base_row", row},
                  {"instruction_count", count},
                  {"address_stride", 1}});
  }
  mlir::Operation *emit(llvm::StringRef name, J attrs) {
    // A transport can finish while a concurrent projection still owns its
    // instruction image. Publish its reload boundary only at the group end.
    if(name=="timeline" && deferTransportDrains &&
        attrs.getString("name").value_or("").starts_with("imem.drain.")) {
      pendingTransportDrain=true;
      return nullptr;
    }
    mlir::OperationState s(loc, ("ftlpu.schedule." + name).str());
    s.addAttributes(dict(attrs).getValue());
    if (name == "vxm") {
      s.addOperands({function.getArgument(0), function.getArgument(0)});
      s.addTypes(function.getArgument(0).getType());
    }
    return b.create(s);
  }
  mlir::Value binding(const Tensor &t, mlir::DictionaryAttr p,
                      std::string access, I index, std::string name,
                      mlir::Value input = {}) {
    // Bindings are hardware addresses even when no FU issue happens to read
    // them. Validate immutable constants and archived outputs as well.
    const auto checkSlices = [&](mlir::ArrayAttr ids) {
      if (!ids) return;
      for (auto id : ids) {
        const I slice = llvm::cast<mlir::IntegerAttr>(id).getInt();
        if (slice < 0 || slice >= target.memory().slices_per_hemisphere)
          throw std::runtime_error("graph binding slice outside target: " + name
              + ", slice=" + std::to_string(slice)
              + ", limit=" + std::to_string(target.memory().slices_per_hemisphere));
      }
    };
    checkSlices(p.getAs<mlir::ArrayAttr>("slices"));
    checkSlices(p.getAs<mlir::ArrayAttr>("page_storage_slices"));
    mlir::OperationState s(loc, "ftlpu.schedule.binding");
    if (input)
      s.addOperands(input);
    s.addTypes(type(&context, t));
    s.addAttributes(
        dict(J{{"access", access},
               {"index", index},
               {"role",
                access == "input"
                    ? (p.getAs<mlir::BoolAttr>("paged_weight") ? "weight"
                                                               : "activation")
                    : "result"},
               {"name", name},
               {"bytes", t.size() * t.bytes()}})
            .getValue());
    s.addAttribute("placement", p);
    return b.create(s)->getResult(0);
  }
  void set(mlir::Operation *o, llvm::StringRef name, I n) {
    o->setAttr(name, b.getI64IntegerAttr(n));
  }
  mlir::Operation *mem(I cycle, mlir::DictionaryAttr p, I plane, std::string opcode,
           I address, I stream, std::array<I, 3> count = {1, 1, 1},
           std::array<I, 3> stride = {0, 0, 0},
           std::array<I, 3> interval = {1, 1, 1}) {
    return emit("mem_transfer", J{{"cycle", cycle},
                           {"hemisphere", I(text(p, "hemisphere") == "west")},
                           {"slice", slices(p).at(plane)},
                           {"bank", field(p, "bank")},
                           {"opcode", opcode},
                           {"address", address},
                           {"packed_stream", stream},
                           {"repeat_count", count[0]},
                           {"repeat_interval", interval[0]},
                           {"address_stride", stride[0]},
                           {"wave_count", count[1]},
                           {"wave_interval", interval[1]},
                           {"wave_address_stride", stride[1]},
                           {"group_count", count[2]},
                           {"group_interval", interval[2]},
                           {"group_address_stride", stride[2]}});
  }
  void vxm(I cycle, I queue = 0, std::string kind = "cast",
           std::string lhs = "stream_f32", I li = 0,
           std::string rhs = "immediate", I ri = 0, std::string source = "west",
           std::string rhsSource = "west", std::string output = "west",
           std::string format = "fp32", I out = -1, I count = 1,
           I interval = 0) {
    J a{{"cycle", cycle},
        {"queue", queue},
        {"opcode", kind},
        {"chain_depth", 8},
        {"lhs_kind", lhs},
        {"lhs_index", li},
        {"lhs_immediate", 0.0},
        {"rhs_kind", rhs},
        {"rhs_index", ri},
        {"rhs_immediate", 0.0},
        {"cast_target", format},
        {"output_stream", out},
        {"repeat_count", count},
        {"repeat_interval", 1},
        {"input_hemisphere", "east"},
        {"output_hemisphere", output == "west" ? "east" : "west"}};
    if (interval) {
      a["repeat_count"] = 1;
      a["wave_count"] = count;
      a["wave_interval"] = interval;
    }
    if (lhs.find("stream") == 0)
      a["lhs_stream_source"] = source;
    if (rhs.find("stream") == 0)
      a["rhs_stream_source"] = rhsSource;
    emit("vxm", std::move(a));
  }
  void sxm(I cycle, std::string h, std::string opcode, V sources,
           V destinations, V map, I count = 1, I interval = 1, I row = -1,
           I waves = 1, I waveInterval = 1, I mapStride = 0) {
    J a{{"cycle", cycle},
        {"hemisphere", I(h == "west")},
        {"opcode", opcode},
        {"source_streams", array(sources)},
        {"destination_streams", array(destinations)},
        {"permute_map", array(map)},
        {"weight_layout", "resident_layout_bridge"},
        {"repeat_count", count},
        {"repeat_interval", interval},
        {"wave_count", waves},
        {"wave_interval", waveInterval}};
    if (row >= 0)
      a["output_row"] = row;
    if (mapStride)
      a["permute_map_stride"] = mapStride;
    if (opcode == "transpose" && sources.size() == 2)
      a["input_row"] = 9;
    emit("sxm", std::move(a));
  }
  I bridgeQueue() {
    I result = std::array<I, 4>{4, 6, 12, 14}[bridges % 4];
    ++bridges;
    return result;
  }
  I bridgeResult(I beat, std::string source, std::string dest, I base) {
    I latency = dest == "east" ? (source == "west" ? 19 : 12)
                               : (source == "west" ? 24 : 17);
    if (source == dest)
      latency += (base - 4) * 2 * (source == "east" ? 1 : -1);
    return beat + latency;
  }
  bool sameCopyFormat(mlir::DictionaryAttr src, mlir::DictionaryAttr dst) {
    const auto bf16Pair = [](mlir::DictionaryAttr p) {
      const auto kind = text(p, "kind");
      return kind == "fp16_hemisphere_pair_planar" ||
             kind == "fp16_pair_planar" ||
             kind == "fp16_mxm_distributed_16" ||
            kind == "fp16_mxm_block4_partition_distributed_16" ||
             kind == "fp16_vxm_distributed_16" ||
             kind == "fp16_scalar_broadcast_planar" ||
             kind == "fp32_quad_planar" ||
             kind == "fp32_scalar_broadcast_planar";
    };
    const auto ss = slices(src), ds = slices(dst);
    return bf16Pair(src) && bf16Pair(dst) &&
        ((ss.size()==2 && ds.size()==2) || (ss.size()==4 && ds.size()==4 &&
         text(src,"kind").find("fp32_")==0 && text(dst,"kind").find("fp32_")==0));
  }
  bool directPassiveCopy(mlir::DictionaryAttr src, mlir::DictionaryAttr dst) {
    if (!sameCopyFormat(src,dst)) return false;
    const auto ss=slices(src), ds=slices(dst);
    return text(src,"hemisphere")!=text(dst,"hemisphere") ||
        llvm::all_of(llvm::zip(ss,ds),[&](auto planes) {
          // FP32 has four byte planes. A shifted quad can cross SR columns
          // for its low pair while its high pair remains in the same one.
          // Every plane needs a real hop; otherwise use the passive bridge.
          return std::get<0>(planes)/group!=std::get<1>(planes)/group;
        });
  }
  void scalarDomain(mlir::DictionaryAttr src, mlir::DictionaryAttr dst, I a,
                    I z, const Domain &d, bool tapLocal = false, I passiveReady = -1) {
    I beat = cursor + 32, q = bridgeQueue(),
      n = product(V(d.count.begin(), d.count.end()));
    auto ss = slices(src), ds = slices(dst);
    std::array<I, 3> intervals = {period, d.count[0] * period,
                                  d.count[0] * d.count[1] * period};
    if (directPassiveCopy(src,dst)) {
      auto *before=&function.front().back();
      // An immediately preceding native frame can prove its own drain.
      // Use that bound only for this direct, cross-side affine transfer.
      if (passiveReady>=cursor && passiveReady<=beat &&
          text(src,"hemisphere")!=text(dst,"hemisphere"))
        beat=passiveReady;
      // The preceding passive domain advanced the cursor past its last MEM
      // write on every superlane. There is no inward ALU operand to launch
      // early here. Reuse that drain only at an adjacent serial boundary.
      if (!deferTransportDrains && !pendingTransportDrain && concurrentTransportStreams.empty() &&
          !transferRegions.empty() && transferRegions.back().last == before) {
        const auto *prior = transportDomains[transferRegions.back().report].getAsObject();
        if (prior && prior->getInteger("end") == cursor)
          beat = cursor;
      }
      // MEM pipelines consecutive vectors with one-cycle issue spacing;
      // superlane skew is a drain latency, not a four-cycle initiation
      // interval. Native Conv/projection domains use the same contract.
      const std::array<I,3> copyIntervals={1,d.count[0],d.count[0]*d.count[1]};
      I maxLatency = 0;
      I copyStream=20;
      const I directions=target.streams().streams_per_direction;
      // Independent mirrored rows on disjoint MEM queues can be in flight
      // together. Rotate closed tap domains through the bridge SR pool.
      if(tapLocal && independentTapStreams && concurrentTransportStreams.empty() &&
         !deferTransportDrains && !ss.empty() && directions-copyStream>=I(ss.size()))
      {
        // A mirrored tap uses the same stream number in both directions.
        // Leave 24..27 free for the score drain and the VXM read pair
        // that overlaps it. Rotate over the remaining complete byte pairs.
        if(directions==32 && ss.size()==2) {
          constexpr std::array<I,4> tapPorts{20,22,28,30};
          copyStream=tapPorts[transferRegions.size()%tapPorts.size()];
        } else copyStream+=I(transferRegions.size()%((directions-copyStream)/ss.size()))*I(ss.size());
      }
      for(;copyStream+I(ss.size())<=directions;++copyStream) {
        bool free=true;
        for(I p=0;p<I(ss.size());++p)
          free &= !concurrentTransportStreams.count(copyStream+p) &&
                  !concurrentTransportStreams.count(directions+copyStream+p);
        if(free)break;
      }
      if(copyStream+I(ss.size())>directions)
        throw GraphSramAllocationFailure("no independent passive transport SR range");
      for (I p = 0; p < I(ss.size()); ++p) {
        I sourceGroup = ss[p] / group, destGroup = ds[p] / group;
        I readStream = copyStream + p, writeStream = copyStream + p, latency = 0;
        if (text(src, "hemisphere") != text(dst, "hemisphere")) {
          readStream += target.streams().streams_per_direction;
          // Passive SR crosses at the VXM input boundary, without traversing
          // the ALU chain. Include the two MEM/bridge boundary cycles only.
          latency = sourceGroup + destGroup + 2;
        } else if (sourceGroup < destGroup) {
          latency = destGroup - sourceGroup;
        } else if (sourceGroup > destGroup) {
          readStream += target.streams().streams_per_direction;
          writeStream += target.streams().streams_per_direction;
          latency = sourceGroup - destGroup;
        }
        mem(beat, src, p, "read", field(src, "base_row") + a,
            readStream, d.count, d.src, copyIntervals);
        mem(beat + latency, dst, p, "write",
            field(dst, "base_row") + z, writeStream, d.count, d.dst,
            copyIntervals);
        if (tapLocal) {
          auto near = change(dst,J{{"hemisphere",text(src,"hemisphere")}});
          mem(beat + sourceGroup - destGroup, near, p, "write_tap",
              field(near,"base_row") + z, readStream, d.count, d.dst, copyIntervals);
        }
        maxLatency = std::max(maxLatency, latency);
      }
      // A passive copy has no ALU pipeline to drain. Its final word is
      // visible after the route latency and the last superlane's skew.
      cursor = beat + (n-1) + maxLatency
          + target.throughput().tile_rows;
      transferRegions.push_back({before->getNextNode(),&function.front().back(),transportDomains.size()});
      transportDomains.push_back(J{{"phase",transportPhase},{"reason",transportReason},{"route",tapLocal?"passive_sr_multicast":"passive_sr"},
          {"local_tap",tapLocal},
          {"start",beat},{"end",cursor},{"vectors",n},{"byte_planes",I(ss.size())},
          {"source_side",text(src,"hemisphere")},{"source_slice",ss[0]},
          {"source_bank",field(src,"bank")},{"source_row",field(src,"base_row")+a},
          {"destination_side",text(dst,"hemisphere")},{"destination_slice",ds[0]},
          {"destination_bank",field(dst,"bank")},{"destination_row",field(dst,"base_row")+z}});
      return;
    }
    if(sameCopyFormat(src,dst)) {
      // A local same-column copy cannot tap its own newly emitted SR.
      // Route unchanged byte planes through the opposite hemisphere instead
      // of using legacy arbitrary-SR/FP32 VXM casts.
      const auto from=text(src,"hemisphere");
      auto temp=placement(ss.size()==4?"fp32_quad_planar":"fp16_pair_planar",
          range(ss.size(),linkerScratchSlice()),from=="east"?"west":"east",0,0,n);
      temp=transportBuffer(temp,{src,dst});
      Domain first=d;first.dst={1,d.count[0],d.count[0]*d.count[1]};
      scalarDomain(src,temp,a,0,first);
      Domain second=d;second.src=first.dst;
      scalarDomain(temp,dst,0,z,second);
      return;
    }
    for (I p = 0; p < I(ss.size()); ++p)
      mem(beat - (ss[p] / group + 1), src, p, "read",
          field(src, "base_row") + a, 32 + p, d.count, d.src, intervals);
    auto from = text(src, "hemisphere"), to = text(dst, "hemisphere");
    vxm(beat - 1, q, "cast", ss.size() == 4 ? "stream_f32" : "stream_bf16", 0,
        "immediate", 0, from, "west", to, "fp32", -1, n);
    vxm(beat - 1, q + 1, "cast", "previous", 0, "immediate", 0, from, "west",
        to, ds.size() == 4 ? "fp32" : "bf16", 24, n);
    I result = bridgeResult(beat, from, to, q);
    for (I p = 0; p < I(ds.size()); ++p)
      mem(result + ds[p] / group + 1, dst, p, "write",
          field(dst, "base_row") + z, 24 + p, d.count, d.dst, intervals);
    cursor = result + n * period + 96;
    transportDomains.push_back(J{{"phase",transportPhase},{"reason",transportReason},{"route","vxm_cast"},
        {"source_kind",text(src,"kind")},{"destination_kind",text(dst,"kind")},
        {"start",beat},{"end",cursor},{"vectors",n},{"byte_planes",I(ss.size())},
        {"source_side",text(src,"hemisphere")},{"source_slice",ss[0]},
        {"destination_side",text(dst,"hemisphere")},{"destination_slice",ds[0]}});
  }
  void copy(mlir::DictionaryAttr src, mlir::DictionaryAttr dst,
            const V &indices, const V &offsets, bool tapLocal = false, I passiveReady = -1) {
    if (tapLocal && (text(src,"hemisphere")=="both" || text(dst,"hemisphere")=="both" ||
                     text(src,"hemisphere")==text(dst,"hemisphere") || !directPassiveCopy(src,dst)))
      throw GraphSramAllocationFailure("multicast requires a disjoint cross-hemisphere route");
    if (text(dst,"hemisphere") == "both") {
      for (auto h : {"east","west"})
        copy(src, change(dst,J{{"hemisphere",h}}), indices, offsets);
      return;
    }
    if (text(src,"hemisphere") == "both")
      src = change(src,J{{"hemisphere",text(dst,"hemisphere")}});
    if (src==dst && indices==offsets) return;
    if (overlap(src, dst)) {
      auto temp = change(
          src,
          J{{"hemisphere", text(src, "hemisphere") == "west" ? "east" : "west"},
            {"slices", array(range(slices(src).size(), linkerScratchSlice()))},
            {"base_row", 0},
            {"bank", text(src, "hemisphere") == "west" ? 0 : 1},
            {"instruction_count", I(indices.size())}});
      temp=transportBuffer(temp,{src,dst});
      copy(src, temp, indices, range(indices.size()));
      copy(temp, dst, range(indices.size()), offsets);
      return;
    }
    Domain d;
    if (affine(indices, offsets, d)) {
      scalarDomain(src, dst, indices[0], offsets[0], d, tapLocal, passiveReady);
      return;
    }
    const bool batchRows=directPassiveCopy(src,dst);
    struct CopyRegion { I source, destination; Domain domain; };
    const auto regions=[&](const V &reads,const V &writes) {
      std::vector<CopyRegion> result;
      I pos=0,n=reads.size();
      while(pos<n) {
        I a=pos+1<n?reads[pos+1]-reads[pos]:0;
        I z=pos+1<n?writes[pos+1]-writes[pos]:0,end=pos+1;
        while(end<n && reads[end]-reads[end-1]==a && writes[end]-writes[end-1]==z)++end;
        const I width=end-pos;
        Domain domain{{width,1,1},{a,0,0},{z,0,0}};
        // Preserve complete affine rows, including partially populated pages.
        constexpr I maxCount=I{1}<<16,maxInterval=(I{1}<<24)-1;
        const auto fits=[](I stride){return stride>=-(I{1}<<19) && stride<(I{1}<<19);};
        if(batchRows && width>1 && width<=maxCount && width<=n-end && fits(a) && fits(z)) {
          const I readRow=reads[end]-reads[pos],writeRow=writes[end]-writes[pos];
          const I limit=std::min({maxCount,maxInterval/width,(n-pos)/width});
          if(fits(readRow) && fits(writeRow)) {
            while(domain.count[1]<limit && reads[end]-reads[end-width]==readRow &&
                  writes[end]-writes[end-width]==writeRow) {
              I column=1;
              while(column<width && reads[end+column]-reads[end+column-1]==a &&
                    writes[end+column]-writes[end+column-1]==z)++column;
              if(column!=width)break;
              ++domain.count[1];end+=width;
            }
            if(domain.count[1]>1) {domain.src[1]=readRow;domain.dst[1]=writeRow;}
          }
        }
        result.push_back({reads[pos],writes[pos],domain});pos=end;
      }
      return result;
    };
    auto best=regions(indices,offsets);
    // These physical queues are disjoint (overlap was handled above), so
    // independent destination words need not follow logical tensor order.
    // Plan a source- or destination-major traversal before forming the affine
    // domain. A token/head/feature view can otherwise fragment one affine
    // address map into thousands of tiny copies and pipeline drains.
    if(batchRows && std::set<I>(offsets.begin(),offsets.end()).size()==offsets.size()) {
      V order=range(indices.size()), reads, writes;
      reads.reserve(indices.size());writes.reserve(offsets.size());
      for(bool sourceMajor:{true,false}) {
        std::sort(order.begin(),order.end(),[&](I a,I b) {
          return sourceMajor?std::tie(indices[a],offsets[a])<std::tie(indices[b],offsets[b])
              :std::tie(offsets[a],indices[a])<std::tie(offsets[b],indices[b]);
        });
        reads.clear();writes.clear();
        for(I i:order) {reads.push_back(indices[i]);writes.push_back(offsets[i]);}
        if(affine(reads,writes,d)) {
          scalarDomain(src,dst,reads.front(),writes.front(),d,tapLocal,passiveReady);
          return;
        }
        auto candidate=regions(reads,writes);
        if(candidate.size()<best.size())best=std::move(candidate);
      }
    }
    for(const auto &part:best)scalarDomain(src,dst,part.source,part.destination,part.domain,tapLocal);
  }
  void unpack(mlir::DictionaryAttr source, mlir::DictionaryAttr dest,
              const V &shape, const V &indices, const V &offsets,
              I onlyResidue = -1, I sourceGroups = 1, bool issueSxm = true) {
    auto wide=function->getParentOfType<mlir::ModuleOp>()->getAttrOfType<mlir::BoolAttr>("ftlpu.sxm_wide");
    bool pairedWords=wide && wide.getValue() && onlyResidue<0 && sourceGroups==1 && issueSxm
        && text(source,"kind")=="fp16_hemisphere_pair_planar"
        && slices(source).size()==2 && slices(dest).size()==2
        && shape[1]%64==0 && indices.size()%32==0;
    for(I i=0;pairedWords && i<I(indices.size());i+=32)
      for(I lane=0;lane<32;++lane)pairedWords &= indices[i]%32==0 && indices[i+lane]==indices[i]+lane;
    if(pairedWords || (planarTransport() && wide && wide.getValue()
        && text(source,"kind")=="fp16_hemisphere_pair_planar" && shape[1]%64==0
        && onlyResidue<0 && sourceGroups==1 && issueSxm)) {
      // Native MXM results alternate N32 words between hemispheres. Interpret
      // each side as its own packed matrix, then use the wide SXM unpack and
      // passive cross-side transport. The legacy VXM bridge cannot select an
      // arbitrary lane stream on a fixed ALU input port.
      const V compactShape{shape[0],shape[1]/2};
      for(I side=0;side<2;++side) {
        V selected,selectedOffsets;
        for(I i=0;i<I(indices.size());++i) {
          const I row=indices[i]/shape[1],column=indices[i]%shape[1];
          if(column/32%2!=side)continue;
          selected.push_back(row*compactShape[1]+column/64*32+column%32);
          selectedOffsets.push_back(offsets[i]);
        }
        if(selected.empty())continue;
        auto from=change(source,J{{"kind","fp16_pair_planar"},{"hemisphere",side?"west":"east"}});
        unpack(from,dest,compactShape,selected,selectedOffsets);
      }
      return;
    }
    bool wholeWords=wide && wide.getValue() && onlyResidue<0 && sourceGroups==1 && issueSxm
        && ((text(source,"kind")=="fp16_pair_planar" && slices(source).size()==2)
            || (text(source,"kind")=="fp32_quad_planar" && slices(source).size()==4))
        && slices(source).size()==slices(dest).size()
        && (text(source,"hemisphere")=="both" || text(dest,"hemisphere")=="both"
            || text(source,"hemisphere")==text(dest,"hemisphere"))
        && indices.size()%32==0 && shape[1]%32==0;
    for(I i=0;wholeWords && i<I(indices.size());i+=32)
      for(I lane=0;lane<32;++lane)wholeWords &= indices[i]%32==0 && indices[i+lane]==indices[i]+lane;
    if(wholeWords) {
      // Repeat a packed word as 32 SXM rows; transposition broadcasts each
      // element to one scalar-planar word. This is the inverse of pack().
      // Wide SXM permutes opaque 16-bit elements. FP32 uses two serial
      // byte-pair passes with identical indices; no arithmetic conversion.
      I nextWord=cursor+32;
      const bool train=pairedBroadcast && !overlap(source,dest) && slices(source).size()==4 &&
          indices.size()==64 && text(dest,"hemisphere")=="both" &&
          text(source,"hemisphere")=="both";
      // Keep the MXM activation and weight ports free during the scalar
      // broadcast. All four SXM reads remain visible to SR arbitration.
      const I sxmBase=train && target.streams().streams_per_direction>=24 ? 20:16;
      for(I plane=0;plane<I(slices(source).size());plane+=2)
      for(I i=0;i<I(indices.size());i+=32) {
        V selected(offsets.begin()+i,offsets.begin()+i+32);
        Domain write;
        if(!affine(range(32),selected,write))throw std::runtime_error("non-affine wide scalar output");
        const std::array<I,3> wi={1,write.count[0],write.count[0]*write.count[1]};
        const auto wordAddress=[&](I i) {return indices[i]%shape[1]/32*shape[0]+indices[i]/shape[1];};
        const I address=wordAddress(i);
        I copies=1, sourceStep=0, destStep=0;
        if (gatherScalarColumns && write.count[0]==32 && i+32<I(indices.size()) && !overlap(source,dest)) {
          sourceStep=wordAddress(i+32)-address;
          destStep=offsets[i+32]-selected.front();
          while (copies<32 && i+32*copies<I(indices.size())) {
            const I next=i+32*copies;
            if (wordAddress(next)!=address+copies*sourceStep) break;
            bool same=true;
            for (I lane=0;lane<32 && same;++lane) same=offsets[next+lane]==selected[lane]+copies*destStep;
            if (!same) break;
            ++copies;
          }
        }
        const I capture=train?nextWord:cursor+32;
        nextWord=capture+copies*ftlpu::sxm_fifo::width;
        I end=capture+80;
        for(I side=0;side<2;++side) {
          const std::string hemi=side?"west":"east";
          if(text(dest,"hemisphere")!="both" && text(dest,"hemisphere")!=hemi)continue;
          if(text(source,"hemisphere")!="both" && text(source,"hemisphere")!=hemi)continue;
          auto from=change(source,J{{"hemisphere",hemi}}),to=change(dest,J{{"hemisphere",hemi}});
          emit("sxm",J{{"cycle",capture},{"hemisphere",side},{"opcode","transpose"},
              {"source_streams",array({sxmBase+side*2,sxmBase+1+side*2})},{"destination_streams",array({36+side*2,37+side*2})},
              {"permute_map",array(range(32))},{"weight_layout","wide_matrix"},
              {"repeat_count",copies},{"repeat_interval",32},{"wave_count",1},{"wave_interval",32}});
          for(I byte=0;byte<2;++byte) {
            const I rd=*target.transport_latency(fc::target::StreamEndpoint::Mem,
                fc::target::StreamEndpoint::SxmInput,fc::target::StreamDirection::East,slices(from)[plane+byte]);
            const I wr=*target.transport_latency(fc::target::StreamEndpoint::SxmResult,
                fc::target::StreamEndpoint::Mem,fc::target::StreamDirection::West,slices(to)[plane+byte]);
            mem(capture-rd,from,plane+byte,"read",field(from,"base_row")+address,sxmBase+side*2+byte,{32,copies,1},{0,sourceStep,0},{1,32,1});
            if (copies>1)
              mem(capture+ftlpu::sxm_fifo::output_offset+wr,to,plane+byte,"write",field(to,"base_row")+selected[0],
                  36+side*2+byte,{32,copies,1},{write.dst[0],destStep,0},{1,32,1});
            else
              mem(capture+ftlpu::sxm_fifo::output_offset+wr,to,plane+byte,"write",field(to,"base_row")+selected[0],
                  36+side*2+byte,write.count,write.dst,wi);
            end=std::max(end,capture+ftlpu::sxm_fifo::output_offset+wr+36);
          }
        }
        cursor=end+(copies-1)*32;
        i+=(copies-1)*32;
      }
      if(text(source,"hemisphere")!="both" && text(dest,"hemisphere")=="both") {
        auto local=change(dest,J{{"hemisphere",text(source,"hemisphere")}});
        auto peer=change(dest,J{{"hemisphere",text(source,"hemisphere")=="east"?"west":"east"}});
        copy(local,peer,offsets,offsets);
      }
      return;
    }
    // SXM operates on one hemisphere. "both" is a storage contract, not a
    // physical SXM endpoint: broadcast the completed scalar words explicitly.
    if (text(dest,"hemisphere") == "both") {
      auto local = change(dest,J{{"hemisphere","east"}});
      unpack(source,local,shape,indices,offsets,onlyResidue,sourceGroups,issueSxm);
      copy(local,change(dest,J{{"hemisphere","west"}}),offsets,offsets);
      return;
    }
    if (text(source,"hemisphere")=="both" && text(dest,"hemisphere")!="both")
      source=change(source,J{{"hemisphere",text(dest,"hemisphere")}});
    if (text(source,"kind")!="fp16_hemisphere_pair_planar" &&
        text(source,"hemisphere")!="both" &&
        text(source,"hemisphere")!=text(dest,"hemisphere")) {
      if (onlyResidue>=0 || offsets.empty() ||
          *std::max_element(offsets.begin(),offsets.end())>=target.memory().sram_depth_rows)
        throw std::runtime_error("cross-hemisphere unpack requires a bounded complete view");
      auto temporary=change(dest,J{{"hemisphere",text(source,"hemisphere")},
          {"slices",array(range(slices(dest).size(),linkerScratchSlice()))},{"bank",0},{"base_row",0}});
      temporary=transportBuffer(temporary,{source,dest});
      unpack(source,temporary,shape,indices,offsets,onlyResidue,sourceGroups,issueSxm);
      copy(temporary,dest,offsets,offsets);
      return;
    }
    if(planarTransport() && wide && wide.getValue() && onlyResidue<0
        && sourceGroups==1 && issueSxm &&
        ((text(source,"kind")=="fp16_pair_planar" && slices(source).size()==2) ||
         (text(source,"kind")=="fp32_quad_planar" && slices(source).size()==4)) &&
        slices(source).size()==slices(dest).size()) {
      // Capture an ordinary packed word for 32 cycles. Wide transpose emits
      // its lanes as scalar rows; write only the lanes requested by the view.
      // Repeated lanes use another capture, so one MEM ICU never writes two
      // different addresses in the same cycle. No chip-size timing constant
      // or distributed16 staging is needed for a partial word.
      struct ScalarWord { I address; std::map<I,I> laneOffsets; };
      std::vector<ScalarWord> groups;
      const bool groupColumns=gatherScalarColumns && !overlap(source,dest);
      std::map<I,std::map<I,V>> wordLanes;
      for(I i=0;i<I(indices.size());++i) {
        const I column=indices[i]%shape[1];
        const I address=(column/32)*shape[0]+indices[i]/shape[1], lane=column%32;
        if (groupColumns) {
          wordLanes[address][lane].push_back(offsets[i]);
        } else {
          if(groups.empty() || groups.back().address!=address || groups.back().laneOffsets.count(lane))
            groups.push_back({address,{}});
          groups.back().laneOffsets[lane]=offsets[i];
        }
      }
      // A capture supplies each lane once. Fill the same capture with the
      // nth use of every requested lane, regardless of logical consumer order.
      for (const auto &[address,lanes]:wordLanes) {
        const size_t first=groups.size();
        for (const auto &[lane,places]:lanes) {
          while (groups.size()<first+places.size()) groups.push_back({address,{}});
          for (size_t n=0;n<places.size();++n) groups[first+n].laneOffsets[lane]=places[n];
        }
      }
      const std::string hemi=text(source,"hemisphere");
      const I side=hemi=="west";
      for(I plane=0;plane<I(slices(source).size());plane+=2)
        for(const auto &word:groups) {
          const I capture=cursor+32; I end=capture+64;
          emit("sxm",J{{"cycle",capture},{"hemisphere",side},{"opcode","transpose"},
              {"source_streams",array({16+side*2,17+side*2})},
              {"destination_streams",array({36+side*2,37+side*2})},
              {"permute_map",array(range(32))},{"weight_layout","wide_matrix"},
              {"repeat_count",1},{"repeat_interval",32},{"wave_count",1},{"wave_interval",32}});
          V beats,rows;
          Domain writes;
          if (gatherScalarColumns) for (auto [lane,offset]:word.laneOffsets) {
            beats.push_back(lane); rows.push_back(offset);
          }
          const bool compact=!beats.empty() && affine(beats,rows,writes);
          if (compact) for (auto &interval:writes.src) interval=std::max<I>(interval,1);
          for(I byte=0;byte<2;++byte) {
            const I rd=*target.transport_latency(fc::target::StreamEndpoint::Mem,
                fc::target::StreamEndpoint::SxmInput,fc::target::StreamDirection::East,slices(source)[plane+byte]);
            const I wr=*target.transport_latency(fc::target::StreamEndpoint::SxmResult,
                fc::target::StreamEndpoint::Mem,fc::target::StreamDirection::West,slices(dest)[plane+byte]);
            mem(capture-rd,source,plane+byte,"read",field(source,"base_row")+word.address,
                16+side*2+byte,{32,1,1});
            if (compact)
              mem(capture+ftlpu::sxm_fifo::output_offset+wr+beats.front(),dest,plane+byte,"write",
                  field(dest,"base_row")+rows.front(),36+side*2+byte,writes.count,writes.dst,writes.src);
            else
              for(auto [lane,offset]:word.laneOffsets)
                mem(capture+ftlpu::sxm_fifo::output_offset+wr+lane,dest,plane+byte,"write",field(dest,"base_row")+offset,
                  36+side*2+byte,{1,1,1});
            end=std::max(end,capture+ftlpu::software::sxm_timing::wide_tile::output_offset+wr+32+target.throughput().tile_rows);
          }
          cursor=end;
        }
      return;
    }
    I rows = shape[0], columns = shape[1];
    bool paired = text(source, "kind") == "fp16_hemisphere_pair_planar";
    I step = paired ? 64 : 32;
    std::map<I, std::set<I>> wordLanes;
    for (I ix : indices)
      wordLanes[ix / 32].insert(ix % 32);
    // Logical short rows occupy separate padded physical words. Combining
    // two 16-column rows does not make a complete 32-lane source word.
    bool full = columns % 32 == 0 && !wordLanes.empty();
    for (auto &p : wordLanes)
      full &= p.second.size() == 32;
    for (I half = 0; half < (paired && full ? 2 : 1); ++half)
      for (I residue = 0; residue < (full ? 8 : std::min(step, columns));
           ++residue) {
        if (onlyResidue >= 0 && residue != onlyResidue) continue;
        V words, offs;
        for (size_t i = 0; i < indices.size(); ++i) {
          I ix = indices[i];
          bool selected = full ? (ix % 8 == residue &&
                                  (!paired || ix % columns / 32 % 2 == half))
                               : (ix % columns % step == residue);
          if (selected) {
            words.push_back((ix % columns / step) * rows + ix / columns);
            offs.push_back(offsets[i]);
          }
        }
        if (words.empty())
          continue;
        auto src = change(
            source, J{{"hemisphere",
                       paired ? ((full ? half : residue / 32) ? "west" : "east")
                              : text(source, "hemisphere")}});
        Domain d;
        if (!affine(words, offs, d))
          throw std::runtime_error("non-affine packed-to-scalar tensor view");
        I count = product(V(d.count.begin(), d.count.end())),
          tile = full ? 0 : (residue % 32) / 8, lane = residue % 8;
        std::array<I, 3> interval = {32, d.count[0] * 32,
                                     d.count[0] * d.count[1] * 32};
        auto ss = slices(src), ds = slices(dest);
        for (I pair = 0; pair < I(ds.size()) / 2; ++pair) {
          I transpose = cursor + 32;
          for (I plane = 0; plane < 2; ++plane)
            mem(transpose - (14 - ss[2 * pair + plane] / group), src,
                2 * pair + plane, "read", field(src, "base_row") + words[0],
                16 + plane, d.count, d.src, interval);
          if (issueSxm) sxm(transpose, text(src, "hemisphere"), "transpose", {16, 17},
              range(16, 16), range(32), d.count[0], 32, -1,
              d.count[1] * d.count[2] * sourceGroups, d.count[0] * 32);
          I permute = transpose + 5;
          bool direct = text(src, "hemisphere") == text(dest, "hemisphere");
          if (ds.size() == 4 && !direct)
            throw std::runtime_error("FP32 unpack requires same hemisphere");
          V map;
          for (I i = 0; i < 32; ++i)
            map.push_back(tile * 8 + i % 8);
          if (issueSxm) sxm(permute, text(src, "hemisphere"), "permute", range(16, 16),
              range(16, 32), map, d.count[0], 32, lane < 7 ? 9 + lane : 7,
              d.count[1] * d.count[2] * sourceGroups, d.count[0] * 32, full ? 8 : 0);
          I result = 0;
          if (!direct) {
            I beat = permute + 15;
            auto from = text(src, "hemisphere"), to = text(dest, "hemisphere");
            vxm(beat - 1, 4, "cast", "stream_bf16", 2 * lane, "immediate", 0,
                from, "west", to, "fp32", -1, count, 32);
            vxm(beat - 1, 5, "cast", "previous", 0, "immediate", 0, "west",
                "west", to, "bf16", 0, count, 32);
            result = bridgeResult(beat, from, to, 4);
          }
          for (I p = 0; p < 2; ++p)
            mem(direct ? permute + 14 - ds[2 * pair + p] / group
                       : result + ds[2 * pair + p] / group + 1,
                dest, 2 * pair + p, "write", field(dest, "base_row") + offs[0],
                direct ? 32 + 2 * lane + p : p, d.count, d.dst, interval);
          cursor = onlyResidue >= 0 ? cursor + count * 32
                                   : permute + count * 32 + 32;
        }
      }
  }
  void pack(mlir::DictionaryAttr source, mlir::DictionaryAttr dest,
            const V &shape, const V &indices, const V &offsets) {
    I rows = shape[0], cols = shape[1], words = rows * (cols / 32);
    if (cols % 32 || (slices(source).size()!=2 && slices(source).size()!=4) ||
        slices(source).size()!=slices(dest).size())
      throw std::runtime_error("unsupported scalar packing geometry/type");
    Domain write;
    if (!affine(range(words), offsets, write))
      throw std::runtime_error("non-affine packed destination");
    std::array<I, 3> intervals = {32, write.count[0] * 32,
                                  write.count[0] * write.count[1] * 32};
    auto wide=function->getParentOfType<mlir::ModuleOp>()->getAttrOfType<mlir::BoolAttr>("ftlpu.sxm_wide");
    const auto writer=text(source,"hemisphere"),reader=text(dest,"hemisphere");
    if (wide && wide.getValue() && (writer=="both" || !selectedScalarPack.empty())) {
      auto local=dest;
      const bool relay=writer!="both" && reader!="both" && writer!=reader;
      const bool mirror=writer!="both" && reader=="both";
      if (writer!="both") {
        if (selectedScalarPack!=(relay?"writer_then_peer":mirror?"writer_then_mirror":"writer_local"))
          throw GraphSramAllocationFailure("scalar pack endpoint disagrees with Plan at "+transportPhase);
        local=change(dest,J{{"hemisphere",writer}});
        if (relay) {
          auto preferred=placement(text(dest,"kind"),range(slices(dest).size(),linkerScratchSlice()),writer,0,0,words);
          local=transportBuffer(preferred,{source,dest});
        }
      }
      // A scalar-planar word repeats its value on every lane. Transposing
      // 32 such words directly yields the desired packed vector in row 0.
      // Wide SXM needs neither the legacy 8-lane masks nor VXM accumulation.
      V reads;
      for(I block=0;block<cols/32;++block)for(I row=0;row<rows;++row)
        for(I lane=0;lane<32;++lane)reads.push_back(indices[row*cols+block*32+lane]);
      // Padded M tiles may repeat the last valid row. Keep that view exact
      // by issuing one 32-scalar transpose per packed destination word.
      // FP32 is an opaque pair of 16-bit planes; transpose both pairs with
      // the same addresses instead of converting through VXM/BF16.
      for(I plane=0;plane<I(slices(source).size());plane+=2)
      for(I word=0;word<words;++word) {
        V selected(reads.begin()+word*32,reads.begin()+(word+1)*32);
        Domain read;
        if(!affine(selected,range(32),read))
          throw std::runtime_error("non-affine scalar-to-wide transpose word");
        const std::array<I,3> ri={1,read.count[0],read.count[0]*read.count[1]};
        const I capture=cursor+32;
        I end=capture+64;
        for(I side=0;side<2;++side) {
          const std::string hemi=side?"west":"east";
          if(text(local,"hemisphere")!="both" && text(local,"hemisphere")!=hemi)continue;
          auto from=change(source,J{{"hemisphere",hemi}}),to=change(local,J{{"hemisphere",hemi}});
          emit("sxm",J{{"cycle",capture},{"hemisphere",side},{"opcode","transpose"},
              {"source_streams",array({16+side*2,17+side*2})},{"destination_streams",array({36+side*2,37+side*2})},
              {"permute_map",array(range(32))},{"weight_layout","wide_matrix"},
              {"repeat_count",1},{"repeat_interval",32},{"wave_count",1},{"wave_interval",32}});
          for(I byte=0;byte<2;++byte) {
            const I rd=*target.transport_latency(fc::target::StreamEndpoint::Mem,
                fc::target::StreamEndpoint::SxmInput,fc::target::StreamDirection::East,slices(from)[plane+byte]);
            const I wr=*target.transport_latency(fc::target::StreamEndpoint::SxmResult,
                fc::target::StreamEndpoint::Mem,fc::target::StreamDirection::West,slices(to)[plane+byte]);
            mem(capture-rd,from,plane+byte,"read",field(from,"base_row")+selected[0],16+side*2+byte,read.count,read.src,ri);
            mem(capture+ftlpu::sxm_fifo::output_offset+wr,to,plane+byte,"write",field(to,"base_row")+(relay?word:offsets[word]),36+side*2+byte);
            end=std::max(end,capture+ftlpu::sxm_fifo::output_offset+wr+4);
          }
        }
        cursor=end;
      }
      if (relay) copy(local,dest,range(words),offsets);
      if (mirror) copy(local,change(dest,J{{"hemisphere",writer=="east"?"west":"east"}}),offsets,offsets);
      return;
    }
    if (planarTransport() || slices(source).size()==4)
      throw GraphSramAllocationFailure(
          "cannot pack " + text(source,"kind") + " (" + text(source,"hemisphere") + ") into " +
          text(dest,"kind") + " (" + text(dest,"hemisphere") + "), region " +
          std::to_string(rows) + "x" + std::to_string(cols) +
          (planarTransport() ? ": wide planar pack requires mirrored source words" :
                               ": FIFO scalar pack supports two BF16 planes, not four FP32 planes"));
    auto staging = placement("fp16_pair_planar", {}, "east", 1, 0);
    for (I slot = 0; slot < 8; ++slot) {
      V selected;
      for (I block = 0; block < cols / 32; ++block)
        for (I row = 0; row < rows; ++row)
          for (I tile = 0; tile < 4; ++tile)
            selected.push_back(
                indices[row * cols + block * 32 + tile * 8 + slot]);
      staging =
          change(staging, J{{"slices", array({32 + slot * 2, 33 + slot * 2})}});
      copy(source, staging, selected, range(selected.size()));
    }
    auto masks = maskPlacement;
    std::array<mlir::DictionaryAttr, 2> ping = {
        placement("fp32_quad_planar", {0, 1, 2, 3}, "east", 1, 0),
        placement("fp32_quad_planar", {4, 5, 6, 7}, "east", 1, 0)};
    for (I tile = 0; tile < 4; ++tile) {
      I transpose = cursor + 32;
      for (I slot = 0; slot < 8; ++slot) {
        staging = change(staging,
                         J{{"slices", array({32 + slot * 2, 33 + slot * 2})}});
        for (I p = 0; p < 2; ++p)
          mem(transpose - (14 - slices(staging)[p] / group), staging, p, "read",
              tile, slot * 2 + p, {words, 1, 1}, {4, 0, 0}, {32, 1, 1});
      }
      sxm(transpose, "east", "transpose", range(16), range(16, 16), range(32),
          words, 32);
      I permute = transpose + 5;
      V map;
      for (I i = 0; i < 32; ++i)
        map.push_back(i % 8);
      sxm(permute, "east", "permute", range(16, 16), range(16, 32), map, words,
          32, 9);
      I beat = permute + 15;
      for (I p = 0; p < 4; ++p)
        mem(beat - (slices(masks)[p] / group + 1), masks, p, "read", field(masks,"base_row")+tile,
            40 + p, {words, 1, 1}, {0, 0, 0}, {32, 1, 1});
      vxm(beat - 1, 0, "multiply", "stream_bf16", 0, "stream_f32", 8, "east",
          "east", "west", "fp32", -1, words, 32);
      I last = 1;
      if (tile) {
        auto previous = ping[(tile - 1) % 2];
        for (I p = 0; p < 4; ++p)
          mem(beat + 1 - (slices(previous)[p] / group + 1), previous, p, "read",
              0, 44 + p, {words, 1, 1}, {1, 0, 0}, {32, 1, 1});
        vxm(beat - 1, 1, "add", "previous", 0, "stream_f32", 12, "west", "east",
            "west", "fp32", -1, words, 32);
        last = 2;
      }
      auto output = tile == 3 ? dest : ping[tile % 2];
      auto hemi = text(output, "hemisphere");
      if (hemi == "both")
        hemi = "east";
      vxm(beat - 1, last, "cast", "previous", 0, "immediate", 0, "west", "west",
          hemi, tile == 3 ? "bf16" : "fp32", 0, words, 32);
      I result = beat + (hemi == "west" ? 18 : 2 * last + 3);
      auto p = change(output, J{{"hemisphere", hemi}});
      for (I plane = 0; plane < I(slices(p).size()); ++plane)
        mem(result + slices(p)[plane] / group + 1, p, plane, "write",
            field(p, "base_row") + (tile == 3 ? offsets[0] : 0), plane,
            tile == 3 ? write.count : std::array<I, 3>{words, 1, 1},
            tile == 3 ? write.dst : std::array<I, 3>{1, 0, 0},
            tile == 3 ? intervals : std::array<I, 3>{32, 1, 1});
      cursor = result + words * 32 + 96;
    }
    if (text(dest, "hemisphere") == "both")
      copy(change(dest, J{{"hemisphere", "east"}}),
           change(dest, J{{"hemisphere", "west"}}), offsets, offsets);
  }
};
