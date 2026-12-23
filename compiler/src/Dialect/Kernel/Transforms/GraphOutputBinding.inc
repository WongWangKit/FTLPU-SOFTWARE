// Linker methods for the physical binding stage.
  std::optional<fc::analysis::MemoryResourceRegion> selectOutputBinding(
      fc::analysis::MemoryResourcePlanner &resources,const fc::analysis::MemoryResourceRequest &request,
      Key key,mlir::DictionaryAttr prototype,fc::analysis::MemoryResourceSearchStats &stats) {
    {
      auto home=allocateGraphOutputRows(resources,request,key,prototype);
      stats=resources.lastSearch();
      {
        mlir::NamedAttrList record;
        record.set("name",s.b.getStringAttr(request.name));
        if (home) {
          record.set("slices",s.b.getDenseI64ArrayAttr(home->slices));
          record.set("banks",s.b.getDenseI64ArrayAttr(home->banks));
          record.set("hemispheres",s.b.getI64IntegerAttr(home->hemispheres));
          record.set("base_row",s.b.getI64IntegerAttr(home->base_row));
          record.set("search_counts",s.b.getDenseI64ArrayAttr({stats.candidates,stats.storage_rejections,stats.queue_rejections}));
          record.set("independent_rows",s.b.getBoolAttr(placedIndependentOutputRows));
        }
        outputBindings.push_back(record.getDictionary(&s.context));
      }
      return home;
    }
  }
  fc::analysis::MemoryAccessInterval accessStage(I index) {
    if(auto found=accessStageCache.find(index);found!=accessStageCache.end())return found->second;
    I begin=index,end=index+1;
    // Enclose the whole concurrent group. No queue may be borrowed between
    // beats of a coarse instruction, including paired/overlapped producers.
    bool changed=true;
    while(changed) {
      changed=false;
      for(I member=begin;member<end && member<I(planner.nodes.size());++member) {
        const auto& node=planner.nodes[member];
        for(I peer=0;peer<I(planner.nodes.size());++peer) {
          const auto& other=planner.nodes[peer];
          if((node.parallel>=0 && node.parallel==other.parallel) ||
              (node.projectionConvGroup>=0 && node.projectionConvGroup==other.projectionConvGroup) ||
              node.projectionSolvePeer==peer || other.projectionSolvePeer==member) {
            if(peer<begin) { begin=peer;changed=true; }
            if(peer>=end) { end=peer+1;changed=true; }
          }
        }
      }
    }
    return accessStageCache[index]={begin,end};
  }
  std::vector<fc::analysis::MemoryResourceCandidate> transportRoutes(I planes, I preferredBank,
                                                                      const std::string &side) {
    V banks{preferredBank};
    for (I bank=0;bank<s.target.memory().banks_per_slice;++bank)
      if (bank!=preferredBank) banks.push_back(bank);
    std::vector<fc::analysis::MemoryResourceCandidate> routes;
    for (I bank:banks) for (I first=0;first+planes<=s.target.memory().slices_per_hemisphere;++first)
      routes.push_back({range(planes,first),{bank},fc::analysis::memoryHemisphereMask(side),0});
    return routes;
  }
  mlir::ArrayAttr encodeRelayBands(const std::vector<fc::analysis::MemoryResourceRegion> &bands) {
    llvm::SmallVector<mlir::Attribute> entries;
    for (const auto &slot:bands) entries.push_back(s.b.getDictionaryAttr({
        s.b.getNamedAttr("bank",s.b.getI64IntegerAttr(slot.banks.front())),
        s.b.getNamedAttr("base_row",s.b.getI64IntegerAttr(slot.base_row)),
        s.b.getNamedAttr("first_slice",s.b.getI64IntegerAttr(slot.slices.front())),
        s.b.getNamedAttr("rows_through",s.b.getI64IntegerAttr(slot.rows))}));
    return s.b.getArrayAttr(entries);
  }
  mlir::ArrayAttr bindPeerRelays() {
    llvm::SmallVector<mlir::Attribute> tiles;
    // The last entry covers gathers of public outputs after all tiles drain.
    for (I n=0;n<=I(planner.nodes.size());++n) {
      mlir::NamedAttrList classes;
      if (peerRelayPlanes) for (std::string side:{"east","west"}) {
        size_t excluded=0;
        std::set<UnpackQueues> sources;
        auto resources=transportConstraints(n,side,{},excluded,&sources);
        for (I planes:peerRelayPlanes.asArrayRef()) for (I bank=0;bank<s.target.memory().banks_per_slice;++bank) {
          const auto key=relayClass(side,planes,bank);
          const auto depth=s.target.memory().sram_depth_rows;
          const auto routes=transportRoutes(planes,bank,side);
          auto bands=resources.drainedScratchBindings(routes,depth);
          classes.set(key,encodeRelayBands(bands));
          if (bank!=0 || (planes!=2 && planes!=4)) continue;
          for (const auto &source:sources) {
            auto blocked=[&](const auto &slot) {
              return (source.first<0 || source.first==slot.banks.front()) &&
                  llvm::any_of(slot.slices,[&](I id){return llvm::is_contained(source.second,id);});
            };
            if (!llvm::any_of(bands,blocked)) continue;
            auto available=routes;
            llvm::erase_if(available,blocked);
            classes.set(key+unpackClass(source),encodeRelayBands(resources.drainedScratchBindings(available,depth)));
          }
        }
      }
      tiles.push_back(classes.getDictionary(&s.context));
    }
    return s.b.getArrayAttr(tiles);
  }
