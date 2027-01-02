  bool independentPeerTap(mlir::DictionaryAttr from,mlir::DictionaryAttr far,I rows) {
    if(!maySharePeer || !adjacentPeer || !graphRegion ||
       graphRegion->barrier!="dynamic_prefetch" ||
       transportNode!=adjacentPeer->owner+1 || s.cursor!=adjacentPeer->end ||
       s.transferRegions.size()!=adjacentPeer->transfers ||
       s.target.streams().streams_per_direction!=32 ||
       rows!=s.target.memory().bytes_per_word ||
       s.independentTapStreams || s.deferTransportDrains || s.pendingTransportDrain ||
       !s.concurrentTransportStreams.empty()) return false;
    const auto peer=slices(adjacentPeer->home), src=slices(from), dst=slices(far);
    if(src.size()!=2 || dst.size()!=2 || peer.size()!=2) return false;
    for(I id:peer)
      if(llvm::is_contained(src,id) || llvm::is_contained(dst,id))return false;
    for(I id:src)if(llvm::is_contained(dst,id))return false;
    // No intervening issue, rendezvous or reload. Bindings alone have no
    // execution time. Both operations belong to the same compute epoch.
    for(auto *op=adjacentPeer->last->getNextNode();op;op=op->getNextNode())
      if(op->hasAttr("cycle") || llvm::isa<fc::schedule::TimelineOp>(op))return false;
    return true;
  }
  V packedWords(const V &shape, const V &ix) {
    V v;
    for (I i : ix)
      v.push_back(i % shape[1] / s.target.memory().bytes_per_word * shape[0] + i / shape[1]);
    return v;
  }
  bool movePackedTranspose(mlir::DictionaryAttr src, mlir::DictionaryAttr dst,
                         const V &sourceShape, const V &destShape,
                         const V &ix, const V &pos) {
    auto wide=s.function->getParentOfType<mlir::ModuleOp>()->getAttrOfType<mlir::BoolAttr>("ftlpu.sxm_wide");
    const bool raggedPlanar = sourceShape.size()==2 && destShape.size()==2 &&
        (sourceShape[0]%32 || sourceShape[1]%32 || destShape[0]%32 || destShape[1]%32) &&
        !src.get("planar_read") && !dst.get("planar_read") &&
        !field(src,"bank_tile_rows") && !field(dst,"bank_tile_rows") &&
        (text(src,"kind")=="fp16_pair_planar" || text(src,"kind")=="fp32_quad_planar") &&
        text(src,"kind")==text(dst,"kind");
    if (s.target.memory().bytes_per_word != 32)
      return wide && wide.getValue() &&
             movePlanarFifoTranspose(src,dst,sourceShape,destShape,ix,pos);
    if (raggedPlanar && wide && wide.getValue() &&
        movePlanarFifoTranspose(src,dst,sourceShape,destShape,ix,pos))
      return true;
    const bool distributed=text(src,"kind")=="fp16_mxm_distributed_16" ||
                           text(src,"kind")=="fp16_vxm_distributed_16";
    const bool fp32=text(src,"kind")=="fp32_quad_planar" && text(dst,"kind")=="fp32_quad_planar";
    const I planes=fp32?4:2;
    const auto sh=text(src,"hemisphere"),dh=text(dst,"hemisphere");
    const auto reject=[&](const char *why) {
      if(getenv("FTLPU_DEBUG_PACKED_COPY")) {
        llvm::errs()<<"wide transpose reject ("<<why<<"): srcKind="<<text(src,"kind")
            <<" dstKind="<<text(dst,"kind")<<" srcSlices="<<slices(src).size()
            <<" dstSlices="<<slices(dst).size()<<" srcShape=["<<sourceShape[0]<<","<<sourceShape[1]<<"]"
            <<" dstShape=["<<destShape[0]<<","<<destShape[1]<<"] ixSize="<<ix.size()
            <<" srcHemi="<<sh<<" dstHemi="<<dh<<" bankTileRows="<<field(src,"bank_tile_rows")<<"\n";
      }
      return false;
    };
    if(!wide || !wide.getValue() ||
       (!distributed && !fp32 && text(src,"kind")!="fp16_pair_planar") ||
       (!fp32 && text(dst,"kind")!="fp16_pair_planar") || slices(src).size()!=(distributed?16:planes) ||
       slices(dst).size()!=planes || sourceShape.size()!=2 || destShape.size()!=2 ||
       sourceShape[1]%32 || destShape[1]%32 || ix.empty() || ix.size()%32 ||
       (distributed && field(src,"bank_tile_rows")))return reject("header");
    std::map<Key,std::map<Key,I>> tiles;
    for(I j=0;j<I(ix.size());++j) {
      const I row=pos[j]/destShape[1],col=pos[j]%destShape[1];
      tiles[{row/32,col/32}][{row%32,col%32}]=ix[j];
    }
    for(const auto &[tile,values]:tiles) {
      const I liveRows=std::min<I>(32,destShape[0]-tile.first*32);
      if(liveRows<1 || values.size()!=size_t(liveRows*32) || !values.count({0,0}))return reject("tile population");
      const I origin=values.at({0,0}),sr=origin/sourceShape[1],sc=origin%sourceShape[1];
      if(sc%32 || sr+32>sourceShape[0] || sc+32>sourceShape[1] || (distributed && sr%32)) {
        if(getenv("FTLPU_DEBUG_PACKED_COPY"))
          llvm::errs()<<"  tile ["<<tile.first<<","<<tile.second<<"] origin="<<origin
              <<" sr="<<sr<<" sc="<<sc<<" sourceRows="<<sourceShape[0]
              <<" sourceColumns="<<sourceShape[1]<<" liveRows="<<liveRows<<"\n";
        return reject("tile origin");
      }
      for(const auto &[rc,index]:values)
        if(index!=(sr+rc.second)*sourceShape[1]+sc+rc.first) {
          if(getenv("FTLPU_DEBUG_PACKED_COPY"))
            llvm::errs()<<"  mapping tile ["<<tile.first<<","<<tile.second<<"] rc=("
                <<rc.first<<","<<rc.second<<") index="<<index<<" expected="
                <<(sr+rc.second)*sourceShape[1]+sc+rc.first
                <<" sr="<<sr<<" sc="<<sc<<" srcCols="<<sourceShape[1]<<"\n";
          return reject("tile mapping");
        }
    }
    // The capture needs only the MEM-to-SXM flight time of the source
    // planes. Place the earliest read after the preceding schedule frontier.
    auto stripes=src.getAs<mlir::ArrayAttr>("window_tiles");
    if(stripes && (distributed || fp32 || sh!="both" || dh!="both" ||
        sourceShape!=V{I(stripes.size())*32,64} || destShape!=V{64,I(stripes.size())*32} ||
        tiles.size()!=2*stripes.size()))
      throw GraphSramAllocationFailure("replan paired window: expected a complete two-sided local transpose");
    V sourceSlices=slices(src);
    if(stripes)for(auto part:stripes) {
      auto home=llvm::cast<mlir::DictionaryAttr>(part);
      if(overlap(home,dst))throw GraphSramAllocationFailure("replan paired window: FIFO port collision");
      for(I id:slices(home))sourceSlices.push_back(id);
    }
    I captureLead=1;
    for (I slice:sourceSlices) {
      const auto latency=s.target.transport_latency(fc::target::StreamEndpoint::Mem,
          fc::target::StreamEndpoint::SxmInput,fc::target::StreamDirection::East,slice);
      captureLead=std::max<I>(captureLead,1+latency.value());
    }
    // Full planar tiles can enter FIFO SXM back-to-back. The MEM ICUs
    // must be distinct: an in-place transpose still needs its drain.
    const bool pipelined=!distributed && !fp32 && sh=="both" && dh=="both" &&
        destShape[0]%32==0 && !overlap(src,dst) && tiles.size()>1 &&
        planner.policies.get("ftlpu.vxm_output_each");
    if(fifoCapture && (distributed || fp32 || sh!="both" || dh!="both" ||
        overlap(src,dst) || src.get("planar_read") || dst.get("planar_read")))
      throw GraphSramAllocationFailure("replan FIFO: expected independent mirrored planar queues");
    const bool split = fifoSideNext.has_value();
    if(split && (stripes || destShape[0]!=2*ftlpu::sxm_fifo::width))
      throw GraphSramAllocationFailure("replan FIFO: paired transpose needs two complete row tiles");
    I nextCapture=fifoCapture.value_or(s.cursor+captureLead);
    for(const auto &[tile,values]:tiles) {
      const I origin=values.at({0,0}),sr=origin/sourceShape[1],sc=origin%sourceShape[1];
      const I sourceWord=distributed
          ? (sr/32*(sourceShape[1]/32)+sc/32)*s.target.throughput().tile_rows
          : sc/32*sourceShape[0]+sr;
      const I destWord=tile.second*destShape[0]+tile.first*32;
      const I liveRows=std::min<I>(32,destShape[0]-tile.first*32);
      // Wide SXM transposes two opaque byte planes per pass. FP32 uses
      // two serial passes over the same matrix tile, preserving all bits.
      for(I planeBase=0;planeBase<planes;planeBase+=2) {
      const I capture=split?fifoSideNext->at(tile.first):stripes?s.cursor+captureLead+tile.second*32:(pipelined || fifoCapture)?nextCapture:s.cursor+captureLead;
      nextCapture=capture+ftlpu::sxm_fifo::width;
      if(split) fifoSideNext->at(tile.first)=nextCapture;
      I end=capture+96;
      for(I side=0;side<2;++side) {
        const std::string hemi=side?"west":"east";
        if((stripes||split) && tile.first!=side)continue;
        if(sh!="both" && sh!=hemi)continue;
        if(sh=="both" && dh!="both" && dh!=hemi)continue;
        const bool cross=dh!="both" && dh!=hemi;
        auto stripe=stripes?llvm::cast<mlir::DictionaryAttr>(stripes[sr/32]):src;
        // The unused RHS ports of unary heads 2 and 6 carry no window
        // operands, even when Exp uses both LUT-capable heads 0 and 4.
        const I resultStream=fifoCapture && !pairedWindows.empty()?38+side*8:36+side*2;
        auto from=s.change(stripe,J{{"hemisphere",hemi}}),to=s.change(dst,J{{"hemisphere",cross?dh:hemi}});
        s.emit("sxm",J{{"cycle",capture},{"hemisphere",side},{"opcode","transpose"},
            {"source_streams",s.array({16+side*2,17+side*2})},{"destination_streams",s.array({resultStream,resultStream+1})},
            {"permute_map",s.array(range(32))},{"weight_layout","wide_matrix"},
            {"repeat_count",1},{"repeat_interval",32},{"wave_count",1},{"wave_interval",32}});
        // distributed16 stripes token rows over eight byte-plane pairs.
        // The pairs feed the SAME SXM tile at successive capture cycles;
        // no intermediate planar MEM image or lane-zero copy is needed.
        for(I pair=0;pair<(distributed?8:1);++pair)for(I byte=0;byte<2;++byte) {
          const I plane=planeBase+pair*2+byte;
          const I rd=*s.target.transport_latency(fc::target::StreamEndpoint::Mem,
              fc::target::StreamEndpoint::SxmInput,fc::target::StreamDirection::East,slices(from)[plane]);
          s.mem(capture+pair-rd,from,plane,"read",field(from,"base_row")+(stripes?0:sourceWord),
              16+side*2+byte,{distributed?4:32,1,1},{1,0,0},{distributed?8:1,1,1});
        }
        for(I byte=0;byte<2;++byte) {
          // Westbound SXM words can cross the existing passive VXM-input
          // boundary into the opposite outward SR, without a MEM relay.
          const I wr=cross
              ? *s.target.transport_latency(fc::target::StreamEndpoint::SxmResult,
                    fc::target::StreamEndpoint::VxmInput,fc::target::StreamDirection::West,0)
                  +1+slices(to)[planeBase+byte]/s.target.streams().mem_slices_per_register_group
              : *s.target.transport_latency(fc::target::StreamEndpoint::SxmResult,
                    fc::target::StreamEndpoint::Mem,fc::target::StreamDirection::West,slices(to)[planeBase+byte]);
          // Capture the full physical tile, but drain only logical rows.
          // Decode views commonly select one token lane from D x 32 data.
          s.mem(capture+ftlpu::sxm_fifo::output_offset+wr,to,planeBase+byte,"write",field(to,"base_row")+destWord,(cross?4+side*2:resultStream)+byte,{liveRows,1,1},{1,0,0});
          end=std::max(end,capture+ftlpu::sxm_fifo::output_offset+wr+36);
        }
      }
      if(split)s.cursor=std::max(s.cursor,end);
      else if(!stripes || tile==tiles.rbegin()->first)s.cursor=end;
      }
      if(sh!="both" && dh=="both") {
        const auto words=range(liveRows,destWord);
        s.copy(s.change(dst,J{{"hemisphere",sh}}),s.change(dst,J{{"hemisphere",sh=="west"?"east":"west"}}),words,words);
      }
      if(fifoCapture) *fifoCapture=nextCapture;
      // Paired probability stripes already own a closed FIFO region.
      // Their final writeback and each consumer are tracked by the
      // physical scheduler. Preserve reload boundaries on other joins.
      else if(!pipelined || (!stripes && tile==tiles.rbegin()->first))
      s.emit("timeline",J{{"name","imem.drain.packed_transpose"},
          {"start",s.cursor-1},{"end",s.cursor}});
    }
    return true;
  }
  void move(mlir::DictionaryAttr src, mlir::DictionaryAttr dst,
            const V &sourceShape, const V &destShape, const V &ix,
            const V &pos) {
    const I word = s.target.memory().bytes_per_word;
    if(auto access=fc::analysis::decodePlanarRead(src)) {
      const I lanes=scalar(src)?1:word;
      V physical;
      for(I index:ix)physical.push_back(access->address(index/sourceShape[1],
          index%sourceShape[1]/lanes)*lanes+index%lanes);
      mlir::NamedAttrList attrs(src);attrs.erase("planar_read");
      move(attrs.getDictionary(&s.context),dst,{field(src,"instruction_count"),lanes},
           destShape,physical,pos);
      return;
    }
    // A reshape changes the logical type, not the producer's physical matrix.
    if (auto shape = src.getAs<mlir::ArrayAttr>("storage_shape")) {
      V physical;
      for (auto d : shape) physical.push_back(llvm::cast<mlir::IntegerAttr>(d).getInt());
      mlir::NamedAttrList attrs(src);
      attrs.erase("storage_shape");
      const I offset = field(src,"storage_offset");
      attrs.erase("storage_offset");
      V physicalIndices = ix;
      for (auto &index : physicalIndices) index += offset;
      move(attrs.getDictionary(&s.context), dst, physical, destShape, physicalIndices, pos);
      return;
    }
    if (src == dst && sourceShape == destShape && ix == pos)
      return;
    const bool bf16NativePair=text(src,"kind")=="fp16_hemisphere_pair_planar"
        && sourceShape.size()==2 && sourceShape[1]%(2*word)==0
        && text(src,"hemisphere")=="both";
    if (text(src, "kind") == "column_partition_planar" ||
        text(src, "kind") == "fp32_hemisphere_pair_planar" || bf16NativePair) {
      // Treat each hemisphere's interleaved N32 blocks as a normal compact
      // planar matrix before recognizing a wide transpose. This also lets a
      // native BF16 projection feed token-lane QDQ without an archive copy.
      const bool interleaved = text(src, "kind") != "column_partition_planar";
      const I half = sourceShape[1] / 2;
      if (sourceShape[1] % (2 * word) || text(src, "hemisphere") != "both")
        throw std::runtime_error("invalid column-partitioned source");
      for (I side = 0; side < 2; ++side) {
        V local, positions;
        for (size_t i = 0; i < ix.size(); ++i)
          if ((interleaved ? (ix[i] % sourceShape[1]) / word % 2
                           : (ix[i] % sourceShape[1]) / half) == side) {
            const I column = ix[i] % sourceShape[1];
            local.push_back(ix[i] / sourceShape[1] * half +
                (interleaved ? (column / (2 * word)) * word + column % word : column % half));
            positions.push_back(pos[i]);
          }
        if (local.empty()) continue;
        auto plane = s.change(src, J{{"hemisphere", side ? "west" : "east"},
            {"kind", slices(src).size() == 4 ? "fp32_quad_planar" : "fp16_pair_planar"}});
        move(plane, dst, {sourceShape[0], half}, destShape, local, positions);
      }
      return;
    }
    if (auto shape = dst.getAs<mlir::ArrayAttr>("storage_shape")) {
      V physical;
      for (auto d : shape) physical.push_back(llvm::cast<mlir::IntegerAttr>(d).getInt());
      mlir::NamedAttrList attrs(dst);
      attrs.erase("storage_shape");
      const I offset=field(dst,"storage_offset");
      attrs.erase("storage_offset");
      V physicalPositions=pos;
      for (auto &index : physicalPositions) index+=offset;
      move(src,attrs.getDictionary(&s.context),sourceShape,physical,ix,physicalPositions);
      return;
    }
    if(moveDenseAttention(src,dst,sourceShape,destShape,ix,pos)) return;
    if (text(src,"kind") == "fp16_vxm_gamma_broadcast" &&
        text(dst,"kind") == "fp16_vxm_gamma_broadcast") {
      const I sourceRows=field(src,"instruction_count"), destRows=field(dst,"instruction_count");
      auto ss=slices(src), ds=slices(dst);
      for (I first=0;first<I(ix.size());) {
        const I sourceSegment=ix[first]/sourceRows, destSegment=pos[first]/destRows;
        I end=first+1;
        while (end<I(ix.size()) && ix[end]/sourceRows==sourceSegment &&
               pos[end]/destRows==destSegment) ++end;
        V reads,writes;
        for (I i=first;i<end;++i) {reads.push_back(ix[i]%sourceRows);writes.push_back(pos[i]%destRows);}
        auto a=s.change(src,J{{"kind","fp16_scalar_broadcast_planar"},
            {"slices",s.array({ss.at(2*sourceSegment),ss.at(2*sourceSegment+1)})}});
        auto z=s.change(dst,J{{"kind","fp16_scalar_broadcast_planar"},
            {"slices",s.array({ds.at(2*destSegment),ds.at(2*destSegment+1)})}});
        s.copy(a,z,reads,writes);
        first=end;
      }
      return;
    }
    if (text(dst,"kind") == "fp16_mxm_activation_planar") {
      // Both MXM activation ports consume the same K32 vector on every
      // reduction beat. Preserve the full address range in each byte pair;
      // this is replication, unlike O-result pairs which partition N.
      auto ids = slices(dst);
      for (I pair = 0; pair < I(ids.size())/2; ++pair) {
        auto physical = s.change(dst,J{{"kind","fp16_pair_planar"},
            {"slices",s.array({ids[2*pair],ids[2*pair+1]})}});
        move(src,physical,sourceShape,destShape,ix,pos);
      }
      return;
    }
    if (text(dst,"kind") == "fp16_pair_planar" && slices(dst).size() >= 4) {
      // Two packed BF16 pairs per hemisphere partition physical feature words.
      // Four planes here describe
      // two vectors, not the four bytes of an FP32 conversion.
      auto ids = slices(dst);
      const I hemispheres = text(dst,"hemisphere") == "both" ? 2 : 1;
      const I pairs=ids.size()/2;
      for (I h = 0; h < hemispheres; ++h)
      for (I pair = 0; pair < pairs; ++pair) {
        V selected, positions;
        for (size_t i = 0; i < pos.size(); ++i) {
          I col = pos[i] % destShape[1];
          if ((col/word)%pairs != pair
              || (hemispheres == 2 && (col/(pairs*word))%2 != h)) continue;
          selected.push_back(ix[i]);
          positions.push_back((pos[i]/destShape[1])*(destShape[1]/(pairs*hemispheres))+
                              (col/(pairs*word*hemispheres))*word+col%word);
        }
        if (selected.empty()) continue;
        auto physical = s.change(dst,J{{"slices",s.array({ids[2*pair],ids[2*pair+1]})},
            {"hemisphere",hemispheres == 2 ? (h ? "west" : "east") : text(dst,"hemisphere")}});
        move(src,physical,sourceShape,{destShape[0],destShape[1]/(pairs*hemispheres)},selected,positions);
      }
      return;
    }
    if (text(src,"kind") == "fp16_pair_planar" && slices(src).size() >= 4) {
      // Dense attention's canonical O result has two independent BF16
      // plane pairs per hemisphere. Split tensor geometry before transport;
      // four BF16 planes must never be interpreted as one FP32/scalar pair.
      const I hemispheres = text(src,"hemisphere") == "both" ? 2 : 1;
      const I pairs=slices(src).size()/2;
      const I columns = sourceShape[1], localColumns = columns/(pairs*hemispheres);
      auto ids = slices(src);
      for (I h = 0; h < hemispheres; ++h)
        for (I pair = 0; pair < pairs; ++pair) {
          V selected, positions;
          for (size_t i = 0; i < ix.size(); ++i) {
            I col = ix[i]%columns;
            if ((col/word)%pairs != pair || (hemispheres == 2 && (col/(pairs*word))%2 != h)) continue;
            selected.push_back((ix[i]/columns)*localColumns+
                (col/(pairs*word*hemispheres))*word+col%word);
            positions.push_back(pos[i]);
          }
          if (selected.empty()) continue;
          auto physical = s.change(src,J{{"slices",s.array({ids[2*pair],ids[2*pair+1]})},
              {"hemisphere",hemispheres == 2 ? (h ? "west" : "east") : text(src,"hemisphere")}});
          move(physical,dst,{sourceShape[0],localColumns},destShape,selected,positions);
        }
      return;
    }
    const auto rowPartitioned = [](mlir::DictionaryAttr placement) {
      const auto kind = text(placement, "kind");
      return kind == "token_partition_planar" || kind == "token_partition_east_first_planar";
    };
    const bool splitSource = rowPartitioned(src);
    if (splitSource || rowPartitioned(dst)) {
      // Resolve both endpoints. A returned token partition has one owner per
      // row; broadcasting a partitioned write would overwrite its peer.
      const auto p = splitSource ? src : dst;
      const auto &shape = splitSource ? sourceShape : destShape;
      const auto &indices = splitSource ? ix : pos;
      const auto owners = p.getAs<mlir::ArrayAttr>("partition_row_sides");
      const auto rows = p.getAs<mlir::ArrayAttr>("partition_row_indices");
      const I height = owners ? field(p, "partition_storage_rows") : (shape[0]+1)/2;
      const I columns = shape[1];
      if (height <= 0 || bool(owners) != bool(rows) ||
          (owners && (I(owners.size()) != shape[0] || I(rows.size()) != shape[0])))
        throw std::runtime_error("invalid token partition row map");
      for (I half=0; half<2; ++half) {
        V local, peer;
        for (size_t i=0; i<indices.size(); ++i) {
          const I row = indices[i]/columns;
          const I owner = owners ? llvm::cast<mlir::IntegerAttr>(owners[row]).getInt() : row/height;
          if (owner != half) continue;
          const I slot = rows ? llvm::cast<mlir::IntegerAttr>(rows[row]).getInt() : row%height;
          local.push_back(slot*columns + indices[i]%columns);
          peer.push_back(splitSource ? pos[i] : ix[i]);
        }
        if (local.empty()) continue;
        const bool west = owners ? half == 1 :
            (half == 0) != (text(p,"kind") == "token_partition_east_first_planar");
        auto plane = s.change(p,J{{"kind", slices(p).size()==4 ? "fp32_quad_planar" : "fp16_pair_planar"},
                                  {"hemisphere", west ? "west" : "east"}});
        if (splitSource) move(plane,dst,{height,columns},destShape,local,peer);
        else move(src,plane,sourceShape,{height,columns},peer,local);
      }
      return;
    }
    const auto distributed = [](mlir::DictionaryAttr p) {
      return text(p, "kind") == "fp16_mxm_distributed_16" ||
             text(p, "kind") == "fp16_vxm_distributed_16";
    };
    if(movePackedTranspose(src,dst,sourceShape,destShape,ix,pos))return;
    if (distributed(src) && scalar(dst)) {
      // A native distributed word contains 32 features. Recurrence consumes
      // one feature broadcast across value lanes, so unpack every feature,
      // rather than copying only the word-aligned element of each group.
      const auto ids = slices(src);
      struct BroadcastSource { mlir::DictionaryAttr placement; I columns; V indices, offsets; };
      std::vector<BroadcastSource> sources;
      for (I lane = 0; lane < 8; ++lane) {
        V selected, positions;
        for (size_t i = 0; i < ix.size(); ++i) {
          const I row = ix[i] / sourceShape[1], col = ix[i] % sourceShape[1];
          if (row % 8 != lane) continue;
          const I physicalWord = (row / word * (sourceShape[1] / word) + col / word)
              * s.target.throughput().tile_rows + row % word / 8;
          selected.push_back(physicalWord * word + col % word);
          positions.push_back(pos[i]);
        }
        if (selected.empty()) continue;
        auto physical = s.change(src, J{{"kind", "fp16_pair_planar"},
            {"slices", s.array({ids[2*lane], ids[2*lane+1]})},
            {"hemisphere", text(src,"hemisphere") == "both"
                ? text(dst,"hemisphere") : text(src,"hemisphere")}});
        const I columns = (*std::max_element(selected.begin(),selected.end()) / word + 1) * word;
        sources.push_back({physical, columns, std::move(selected), std::move(positions)});
      }
      // The source pairs feed the same SXM streams. Schedule them as one
      // source-pair domain per residue instead of restarting all eight SXM
      // programs for every distributed pair. MEM queues retain their own
      // affine addresses; no FU instruction stream is generated/compressed.
      bool grouped = sources.size() > 1 && slices(dst).size() == 2
          && text(dst,"hemisphere") != "both";
      for (I residue = 0; grouped && residue < 8; ++residue) {
        std::array<I,3> counts{};
        for (size_t n = 0; grouped && n < sources.size(); ++n) {
          const auto &source = sources[n];
          grouped &= text(source.placement,"hemisphere") == text(dst,"hemisphere");
          std::map<I,std::set<I>> lanes;
          V words, offsets;
          for (size_t j = 0; j < source.indices.size(); ++j) {
            I ix = source.indices[j];
            lanes[ix/32].insert(ix%32);
            if (ix%8 == residue) { words.push_back(ix/32); offsets.push_back(source.offsets[j]); }
          }
          for (auto &entry : lanes) grouped &= entry.second.size() == 32;
          Domain domain;
          grouped &= !words.empty() && affine(words, offsets, domain);
          if (!grouped) break;
          if (n == 0) counts = domain.count;
          else grouped &= counts == domain.count;
        }
      }
      if (grouped) {
        for (I residue = 0; residue < 8; ++residue) {
          for (size_t n = 0; n < sources.size(); ++n) {
            const auto &source = sources[n];
            s.unpack(source.placement, dst, {1,source.columns}, source.indices,
                     source.offsets, residue, sources.size(), n == 0);
          }
          s.cursor += 69;
        }
      } else {
        for (const auto &source : sources)
          s.unpack(source.placement, dst, {1,source.columns}, source.indices, source.offsets);
      }
      return;
    }
    if (distributed(src) || distributed(dst)) {
      std::map<Key,Key> words;
      for(size_t i=0;i<ix.size();++i) {
        const I sc=ix[i]%sourceShape[1],dc=pos[i]%destShape[1];
        const Key sourceWord{ix[i]/sourceShape[1],sc/word};
        const Key destWord{pos[i]/destShape[1],dc/word};
        auto [entry,inserted]=words.emplace(destWord,sourceWord);
        if(sc%word!=dc%word || (!inserted && entry->second!=sourceWord))
          throw std::runtime_error("distributed MEM copy requires lane-preserving words: "+s.transportPhase);
      }
      for (I sl = 0; sl < (distributed(src) ? 8 : 1); ++sl)
        for (I dl = 0; dl < (distributed(dst) ? 8 : 1); ++dl) {
          V a, z;
          for (size_t i = 0; i < ix.size(); ++i)
            if (ix[i] % sourceShape[1] % word == 0 &&
                (!distributed(src) ||
                 ix[i] / sourceShape[1] % 8 == sl) &&
                (!distributed(dst) ||
                 pos[i] / destShape[1] % 8 == dl)) {
              a.push_back(ix[i]);
              z.push_back(pos[i]);
            }
          if (a.empty())
            continue;
          auto geometry = [&](mlir::DictionaryAttr p, const V &shape,
                              const V &logical, I lane) {
            if (!distributed(p))
              return std::make_pair(p, packedWords(shape, logical));
            V words;
            for (I l : logical) {
              I row = l / shape[1];
              words.push_back((row / word * (shape[1] / word) + l % shape[1] / word) *
                                  s.target.throughput().tile_rows +
                              row % word / 8);
            }
            auto ids = slices(p);
            p = s.change(
                p, J{{"slices", s.array({ids[2 * lane], ids[2 * lane + 1]})}});
            return std::make_pair(p, words);
          };
          auto from = geometry(src, sourceShape, a, sl),
               to = geometry(dst, destShape, z, dl);
          for (auto h : {"east", "west"})
            if (text(to.first, "hemisphere") == h ||
                text(to.first, "hemisphere") == "both") {
              auto source = s.change(
                  from.first,
                  J{{"hemisphere", text(from.first, "hemisphere") == "both"
                                       ? h
                                       : text(from.first, "hemisphere")}});
              s.copy(source, s.change(to.first, J{{"hemisphere", h}}),
                     from.second, to.second);
            }
        }
      return;
    }
    if (scalar(src) && scalar(dst)) {
      s.copy(src, dst, ix, pos);
      return;
    }
    if (!scalar(src) && scalar(dst)) {
      s.unpack(src, dst, sourceShape, ix, pos);
      return;
    }
    if (!scalar(src)) {
      // A repeated scalar view is not a packed-word copy. Every lane of a
      // destination word names the same source element (e.g. gamma[t,h]
      // expanded over value channels). Extract/broadcast that element with
      // SXM; selecting only source indices divisible by 32 silently drops
      // the other heads and leaves destination words uninitialized.
      bool broadcast = !ix.empty() && ix.size()%word==0 && destShape[1]%word==0;
      V broadcastIndices, broadcastOffsets;
      for(I i=0;broadcast && i<I(ix.size());i+=word) {
        broadcast &= pos[i]%destShape[1]%word==0;
        for(I lane=0;broadcast && lane<word;++lane)
          broadcast &= ix[i+lane]==ix[i] && pos[i+lane]==pos[i]+lane;
        if(broadcast) {
          broadcastIndices.push_back(ix[i]);
          broadcastOffsets.push_back(pos[i]%destShape[1]/word*destShape[0]+pos[i]/destShape[1]);
        }
      }
      if(broadcast) {
        auto wide=s.function->getParentOfType<mlir::ModuleOp>()->getAttrOfType<mlir::BoolAttr>("ftlpu.sxm_wide");
        const auto sh=text(src,"hemisphere"),dh=text(dst,"hemisphere");
        const auto ss=slices(src),ds=slices(dst);
        if(wide && wide.getValue() && (ss.size()==2 || ss.size()==4) && ss.size()==ds.size()
            && (sh=="both" || sh==dh)) {
          // Repeat one packed word for a full wide-SXM tile. Its transposed
          // row l is the scalar from source lane l broadcast to all 32 lanes.
          // FP32 uses two byte-pair passes without narrowing. Each additional
          // destination word is another tile issue, never a legacy tile8
          // permute instruction on the wide SXM.
          std::map<I,std::map<I,V>> gathers;
          for(size_t j=0;j<broadcastIndices.size();++j) {
            const I index=broadcastIndices[j],col=index%sourceShape[1];
            const I address=col/word*sourceShape[0]+index/sourceShape[1];
            gathers[address][col%word].push_back(broadcastOffsets[j]);
          }
          for(const auto &[address,lanes]:gathers) {
            I copies=0;for(const auto &[lane,offsets]:lanes)copies=std::max<I>(copies,offsets.size());
            for(I copy=0;copy<copies;++copy) {
              V beats,offsets;
              for(const auto &[lane,places]:lanes)if(copy<I(places.size())) {
                beats.push_back(lane);offsets.push_back(places[copy]);
              }
              Domain write;
              if(!affine(beats,offsets,write))
                throw std::runtime_error("non-affine wide scalar broadcast destinations");
              auto intervals=write.src;
              for(auto &interval:intervals)interval=std::max<I>(1,interval);
              for(I plane=0;plane<I(ss.size());plane+=2) {
                const I capture=s.cursor+32;I end=capture+96;
                for(I side=0;side<2;++side) {
                  const std::string hemi=side?"west":"east";
                  if(dh!="both" && dh!=hemi)continue;
                  auto from=s.change(src,J{{"hemisphere",hemi}}),to=s.change(dst,J{{"hemisphere",hemi}});
                  s.emit("sxm",J{{"cycle",capture},{"hemisphere",side},{"opcode","transpose"},
                      {"source_streams",s.array({16+side*2,17+side*2})},
                      {"destination_streams",s.array({36+side*2,37+side*2})},
                      {"permute_map",s.array(range(32))},{"weight_layout","wide_matrix"},
                      {"repeat_count",1},{"repeat_interval",32},{"wave_count",1},{"wave_interval",32}});
                  for(I byte=0;byte<2;++byte) {
                    const I rd=*s.target.transport_latency(fc::target::StreamEndpoint::Mem,
                        fc::target::StreamEndpoint::SxmInput,fc::target::StreamDirection::East,ss[plane+byte]);
                    const I wr=*s.target.transport_latency(fc::target::StreamEndpoint::SxmResult,
                        fc::target::StreamEndpoint::Mem,fc::target::StreamDirection::West,ds[plane+byte]);
                    s.mem(capture-rd,from,plane+byte,"read",field(src,"base_row")+address,
                        16+side*2+byte,{32,1,1},{0,0,0});
                    s.mem(capture+ftlpu::software::sxm_timing::wide_tile::output_offset+wr+beats[0],to,plane+byte,"write",field(dst,"base_row")+offsets[0],
                        36+side*2+byte,write.count,write.dst,intervals);
                    end=std::max(end,capture+ftlpu::software::sxm_timing::wide_tile::output_offset+wr+beats.back()+4);
                  }
                }
                s.cursor=end;
              }
              // All SXM output words and MEM writes have drained. Large
              // State broadcasts must permit physical iMEM reloads instead
              // of exceeding the finite transpose/read/write queues.
              s.emit("timeline",J{{"name","imem.drain.scalar_broadcast"},
                  {"start",s.cursor-1},{"end",s.cursor}});
            }
          }
          return;
        }
        s.unpack(src,dst,sourceShape,broadcastIndices,broadcastOffsets);
        return;
      }
      I columns = sourceShape[1], rows = sourceShape[0];
      // Passive SR transport copies complete words; it cannot move one
      // source lane into a different destination lane. In particular a
      // flattened/reshaped transpose must not fall through here when the
      // full-tile SXM recognizer above cannot represent its source geometry.
      // Validate each touched destination word before selecting lane zero
      // to emit the copy. A short final word may contain undefined padding,
      // but every logical lane of that word must come from the same source.
      struct WordCopy { I source=-1; std::set<I> lanes; };
      std::map<I,WordCopy> wordCopies;
      for(size_t i=0;i<ix.size();++i) {
        const I sourceLane=ix[i]%columns%word;
        const I destinationColumn=pos[i]%destShape[1];
        const I destinationLane=destinationColumn%word;
        const I sourceWord=(ix[i]%columns/word)*rows+ix[i]/columns;
        const I destinationWord=(destinationColumn/word)*destShape[0]+pos[i]/destShape[1];
        auto &copy=wordCopies[destinationWord];
        if(sourceLane!=destinationLane || (copy.source>=0 && copy.source!=sourceWord)) {
          if(getenv("FTLPU_DEBUG_PACKED_COPY")) {
            llvm::errs()<<"packed copy mismatch: i="<<i<<" ix="<<ix[i]<<" pos="<<pos[i]
                <<" columns="<<columns<<" rows="<<rows<<" word="<<word
                <<" sourceLane="<<sourceLane<<" destinationLane="<<destinationLane
                <<" sourceWord="<<sourceWord<<" destinationWord="<<destinationWord
                <<" priorSource="<<copy.source
                <<" destShape=["<<destShape[0]<<","<<destShape[1]<<"]"
                <<" sourceShape=["<<sourceShape[0]<<","<<sourceShape[1]<<"]\n";
          }
          throw std::runtime_error("packed MEM copy requires lane-preserving words; materialize the logical matrix before transpose: "+s.transportPhase);
        }
        copy.source=sourceWord;copy.lanes.insert(destinationLane);
      }
      for(const auto &[destination,copy]:wordCopies) {
        const I column=destination/destShape[0]*word;
        const I validLanes=std::min<I>(word,destShape[1]-column);
        if(I(copy.lanes.size())!=validLanes || !copy.lanes.count(0))
          throw std::runtime_error("packed MEM copy cannot write a partial logical word: "+s.transportPhase);
      }
      bool paired = text(src, "kind") == "fp16_hemisphere_pair_planar";
      // For a non-partitioned packed source the east and west iterations
      // write exactly the same destination words. West was the last writer.
      // Elide the overwritten east transfer only for disjoint physical
      // queues; in-place moves may need the original snapshot ordering.
      const auto elide=planner.policies.getAs<mlir::BoolAttr>("ftlpu.elide_overwritten_packed_copies");
      const bool eastOverwritten = (!elide || elide.getValue()) && !paired &&
          text(src,"hemisphere")=="both" && !overlap(src,dst);
      for (auto h : {"east", "west"})
        if (!(eastOverwritten && llvm::StringRef(h)=="east") &&
            (text(src, "hemisphere") == h || text(src, "hemisphere") == "both")) {
          V words, positions;
          for (size_t i = 0; i < ix.size(); ++i)
            if (ix[i] % columns % word == 0 &&
                (!paired ||
                 ix[i] % columns / word % 2 == I(std::string(h) == "west"))) {
              words.push_back((ix[i] % columns / (paired ? 2*word : word)) * rows +
                              ix[i] / columns);
              positions.push_back(pos[i]);
            }
          if (words.empty())
            continue;
          auto offsets = packedWords(destShape, positions);
          // An inward SR passes the nearer local MEM before crossing to the
          // other hemisphere. Both writes can tap one read of each byte plane.
          auto from = s.change(src, J{{"hemisphere", h}});
          const auto multicast=planner.policies.getAs<mlir::BoolAttr>("ftlpu.passive_sr_multicast");
          if (((multicast && multicast.getValue()) || s.consumerMulticast) && text(dst,"hemisphere")=="both" && !overlap(from,dst) &&
              s.sameCopyFormat(from,dst)) {
            const auto sourceSlices=slices(from), destSlices=slices(dst);
            bool inward=true;
            for (size_t p=0;p<sourceSlices.size();++p)
              inward &= sourceSlices[p]/s.group > destSlices[p]/s.group;
            // Ring wrap and row replacement split an otherwise contiguous
            // source. Every disjoint MEM read run admits the same local tap.
            if (inward) {
              auto far=s.change(dst,J{{"hemisphere",llvm::StringRef(h)=="west"?"east":"west"}});
              if(independentPeerTap(from,far,I(words.size()))) {
                llvm::SaveAndRestore<std::set<I>> lease(s.concurrentTransportStreams);
                const I streams=s.target.streams().streams_per_direction;
                for(I lane:{20,21}) {
                  s.concurrentTransportStreams.insert(lane);
                  s.concurrentTransportStreams.insert(lane+streams);
                }
                sharedStart=s.cursor=adjacentPeer->begin;
                s.copy(from,far,words,offsets,true,adjacentPeer->passiveReady);
                if(adjacentPeer->passiveReady>=0 && graphRegion->originalCursor==adjacentPeer->end &&
                   graphRegion->firstTransferRegion==adjacentPeer->transfers &&
                   s.transferRegions.size()==adjacentPeer->transfers+1 &&
                   s.cursor<adjacentPeer->end) {
                  graphRegion->tapEnd=s.cursor;
                  graphRegion->peerSlices=slices(adjacentPeer->home);
                }
                s.cursor=std::max(s.cursor,adjacentPeer->end);
                adjacentPeer.reset();
              } else s.copy(from,far,words,offsets,true);
              continue;
            }
          }
          for (auto dh : {"east", "west"})
            if (text(dst, "hemisphere") == dh ||
                text(dst, "hemisphere") == "both")
              s.copy(s.change(src, J{{"hemisphere", h}}),
                     s.change(dst, J{{"hemisphere", dh}}), words, offsets);
        }
      return;
    }
    std::set<I> rr, cc;
    for (I p : pos) {
      rr.insert(p / destShape[1]);
      cc.insert(p % destShape[1]);
    }
    if (rr.size() * cc.size() != pos.size() || cc.size() % 32)
      throw std::runtime_error(
          "scalar packing requires rectangular tensor view");
    V order = range(pos.size());
    std::sort(order.begin(), order.end(),
              [&](I a, I b) { return pos[a] < pos[b]; });
    V sorted, first;
    for (I o : order)
      sorted.push_back(ix[o]);
    for (I c = 0; c < I(cc.size()); c += 32)
      for (I row = 0; row < I(rr.size()); ++row)
        first.push_back(pos[order[row * cc.size() + c]]);
    s.pack(src, dst, {I(rr.size()), I(cc.size())}, sorted,
           packedWords(destShape, first));
  }
  // Merge consecutive rows of an explicitly selected FP32 gather. The
  // binding phase still owns every range. Require a complete physical and
  // SSA certificate for every row, then run the ordinary transfer emitter
  // on each maximal subrange. Never extend a single-row broadcast.
  bool movePlanarRows(const Tensor &value,mlir::DictionaryAttr dest) {
    const I word=s.target.memory().bytes_per_word;
    if(!planner.panelQueryPipeline || weightPingPong || s.deferTransportDrains ||
       s.pendingTransportDrain || !s.concurrentTransportStreams.empty() ||
       value.dtype!="f32" || value.shape.size()!=2 || value.shape[1]!=word ||
       value.shape[0]<2 || value.shape[0]>word || I(value.refs.size())!=value.size())return false;
    auto plain=[&](mlir::DictionaryAttr home,I n) {
      return home && text(home,"kind")=="fp32_quad_planar" &&
             text(home,"hemisphere")=="both" && field(home,"instruction_count")==n &&
             field(home,"address_stride",1)==1 && !field(home,"bank_tile_rows") &&
             !home.get("storage_shape") && !home.get("storage_offset") &&
             !home.get("native_read_home") && !home.get("planar_read") &&
             !home.get("broadcast_row_repeat") && slices(home).size()==4;
    };
    if(!plain(dest,value.shape[0]))return false;
    struct Run { I row,count,node; mlir::DictionaryAttr source; };
    std::vector<Run> runs;
    I last=-1;
    for(I i=0;i<value.shape[0];++i) {
      auto ref=value.refs[i*word];
      if(ref.node<=last || ref.output || ref.index)return false;
      last=ref.node;
      const auto &p=planner.nodes.at(last);
      if(!p.function || !p.function->hasAttr("ftlpu.column_rows") ||
         p.outputs.size()!=1 || p.outputs[0].shape!=V{1,word} ||
         p.outputs[0].dtype!="f32" || p.deviceTaskDrain)return false;
      for(I j=0;j<word;++j) {
        auto r=value.refs[i*word+j];
        if(r.node!=ref.node || r.output || r.index!=j)return false;
      }
      auto h=cache.at({ref.node,0});
      if(!plain(h,1) || overlap(h,dest))return false;
      if(!runs.empty()) {
        auto &run=runs.back();
        auto row=field(run.source,"base_row")+run.count;
        if(row<s.target.memory().sram_depth_rows &&
           s.change(run.source,J{{"base_row",row}})==h) {
          ++run.count;
          continue;
        }
      }
      runs.push_back({i,1,ref.node,h});
    }
    if(I(runs.size())>=value.shape[0])return false;
    for(auto &run:runs) {
      auto src=s.change(run.source,J{{"instruction_count",run.count}});
      I begin=s.cursor;
      move(src,dest,{run.count,word},value.shape,range(run.count*word),
           range(run.count*word,run.row*word));
      if(s.cursor>begin)s.emit("timeline",J{{"name","mem_materialize."+planner.nodes[run.node].name},
          {"start",begin},{"end",s.cursor}});
    }
    return true;
  }
  void materialize(const Tensor &value, mlir::DictionaryAttr dest,
                   bool allowSerialDrains = false, Key port={-1,-1}) {
    if (auto owner=dest.getAs<mlir::DictionaryAttr>("native_read_home")) {
      // The local VXM port reads the producer in place. Only its peer
      // needs the staging allocation that the fixed-port chain reserved.
      mlir::NamedAttrList peer(dest);
      peer.erase("native_read_home");
      peer.set("hemisphere",s.b.getStringAttr(text(owner,"hemisphere")=="east"?"west":"east"));
      materialize(value,peer.getDictionary(&s.context),allowSerialDrains,port);
      return;
    }
    if(!allowSerialDrains && movePlanarRows(value,dest))return;
    if(s.consumerMulticast) if(auto home=contiguousPairView(value)) {
      const I begin=s.cursor;
      move(home,dest,value.shape,value.shape,range(value.size()),range(value.size()));
      if(s.cursor>begin)s.emit("timeline",J{{"name","mem_materialize.native_column_view"},
          {"start",begin},{"end",s.cursor}});
      return;
    }
    std::map<Key, std::pair<V, V>> segments;
    for (size_t i = 0; i < value.refs.size(); ++i) {
      auto ref = value.refs[i];
      auto &p = segments[{ref.node, ref.output}];
      p.first.push_back(ref.index);
      p.second.push_back(i);
    }
    for (auto &kv : segments) {
      I begin=s.cursor;
      auto source=cache.at(kv.first);
      const auto &producer=planner.nodes[kv.first.first].outputs[kv.first.second];
      // A paired projection stripes successive N groups by bank, retaining
      // their original row offsets. A passive mirror reads a single group.
      const I stripe=field(source,"bank_tile_rows");
      if(stripe && text(source,"kind")=="fp16_hemisphere_pair_planar" &&
         !kv.second.first.empty()) {
        auto bankOf=[&](I ix) {
          const I columns=producer.shape.at(1);
          const I group=(ix%columns)/(2*s.target.memory().bytes_per_word);
          const I offset=group*producer.shape[0]+ix/columns;
          return field(source,"bank") ^ ((offset/stripe)%2);
        };
        const I bank=bankOf(kv.second.first.front());
        if(llvm::any_of(kv.second.first,[&](I ix){return bankOf(ix)!=bank;}))
          throw GraphSramAllocationFailure("replan paired result: mirror spans multiple banks");
        source=s.change(source,J{{"bank",bank},{"bank_tile_rows",0}});
      }
      // indexed_view truncate_bf16 is a byte-plane view, including when a
      // later GEMM materializes a non-contiguous tile of the State. Preserve
      // that contract instead of invoking an arithmetic FP32->BF16 bridge.
      if (value.dtype=="bf16" && producer.dtype=="f32") {
        const auto ids=slices(source);auto kind=text(source,"kind");
        if (ids.size()!=4 || (kind!="fp32_quad_planar" &&
            kind!="fp32_scalar_broadcast_planar" && kind!="token_partition_planar" &&
            kind!="token_partition_east_first_planar"))
          throw std::runtime_error("BF16 truncating view requires FP32 byte-plane storage");
        if(kind=="fp32_quad_planar")kind="fp16_pair_planar";
        if(kind=="fp32_scalar_broadcast_planar")kind="fp16_scalar_broadcast_planar";
        source=s.change(source,J{{"kind",kind},{"slices",s.array({ids[2],ids[3]})}});
      }
      llvm::SaveAndRestore<bool> paired(s.pairedBroadcast,!pairedWindows.empty());
      llvm::SaveAndRestore<bool> columns(s.gatherScalarColumns,scalarColumnGathers.count({port,kv.first})!=0);
      const auto route=selectedPackRoutes.find({port,kv.first});
      llvm::SaveAndRestore<llvm::StringRef> selected(s.selectedScalarPack,
          route==selectedPackRoutes.end()?llvm::StringRef{}:llvm::StringRef(route->second));
      // A two-column frame reads only column (side xor reader) on
      // each side. Gather the MXM partial into that ingress alone. A
      // single logical column can span several M slices of different
      // producers, so partition by destination index, not source side.
      const I word=s.target.memory().bytes_per_word;
      const Node *consumer=port.first>=0 && port.first<I(planner.nodes.size())
          ? &planner.nodes[port.first] : nullptr;
      const I reader=consumer && consumer->projectionPageSum ? consumer->pairedColumnReader : -1;
      const auto &owner=planner.nodes.at(kv.first.first);
      if(consumer && consumer->replicatedBf16Words && port.second==0) {
        // C2C has already populated all lanes of each external scalar word.
        // Validate the complete destination lane map before copying one word.
        const auto &[ix,pos]=kv.second;
        if(!owner.replicatedBf16Words || text(source,"kind")!="fp16_scalar_broadcast_planar" ||
           text(dest,"kind")!="fp16_pair_planar" || value.shape.size()!=2 ||
           value.shape[1]%word || ix.size()%word || wordPlaneCount(dest)!=2)
          throw std::runtime_error("invalid scalar ingress for depthwise filter");
        V reads,writes;
        for(I i=0;i<I(ix.size());i+=word) {
          if(pos[i]%word)throw std::runtime_error("unaligned depthwise scalar word");
          for(I lane=0;lane<word;++lane)
            if(ix[i+lane]!=ix[i] || pos[i+lane]!=pos[i]+lane)
              throw std::runtime_error("incomplete depthwise scalar replication");
          reads.push_back(ix[i]);
          writes.push_back(pos[i]%value.shape[1]/word*value.shape[0]+pos[i]/value.shape[1]);
        }
        s.copy(source,dest,reads,writes);
      } else if(owner.replicatedBf16Words && text(source,"kind")=="fp16_pair_planar") {
        // Each ordinary channel-major filter word has identical lanes.
        // Its chosen representative is lane zero, including repeated heads.
        if(!consumer || !consumer->recurrent || port.second<0 || port.second>1 ||
           text(dest,"kind")!="fp16_scalar_broadcast_planar" || producer.shape.size()!=2 ||
           producer.shape[1]%word || wordPlaneCount(source)!=2)
          throw std::runtime_error("invalid scalar reader for replicated filter output");
        V reads;
        for(I index:kv.second.first) {
          if(index%word)throw std::runtime_error("unaligned replicated filter result");
          reads.push_back(index%producer.shape[1]/word*producer.shape[0]+index/producer.shape[1]);
        }
        s.copy(source,dest,reads,kv.second.second);
      } else if(reader>=0 && reader<2 && port.second>=0 && port.second<2 &&
          consumer->inputs.size()==2 && &value==&consumer->inputs[port.second] &&
          value.dtype=="f32" && value.shape.size()==2 && value.shape[1]==2*word &&
          producer.dtype=="f32" && text(source,"kind")=="fp32_hemisphere_pair_planar" &&
          text(dest,"kind")=="fp32_quad_planar" && text(dest,"hemisphere")=="both" &&
          !dest.get("storage_shape") && !dest.get("storage_offset") && !dest.get("planar_read") &&
          !dest.get("native_read_home") && field(dest,"instruction_count")==2*value.shape[0]) {
        // Each source hemisphere serves a different column. For an inverted
        // reader the two passive routes use opposite bridges. The inbound
        // and outbound stream directions are separate, but each local MEM
        // queue must still be exclusively readable or writable.
        const auto local=s.change(source,J{{"kind","fp32_quad_planar"},{"hemisphere","east"}});
        const auto ingress=s.change(dest,J{{"hemisphere",reader?"west":"east"}});
        const bool independent=graphScheduleEnabled && (!reader || !overlap(source,dest)) &&
            !s.deferTransportDrains && !s.pendingTransportDrain &&
            s.concurrentTransportStreams.empty() && !s.pairedBroadcast &&
            !source.get("storage_shape") && !source.get("storage_offset") &&
            !source.get("planar_read") && text(source,"hemisphere")=="both" &&
            producer.shape.size()==2 && producer.shape[1]%(2*word)==0 &&
            s.directPassiveCopy(local,ingress) && kv.second.first.size()==kv.second.second.size() &&
            llvm::all_of(llvm::zip(kv.second.first,kv.second.second),[&](auto ids) {
              return (std::get<0>(ids)%producer.shape[1])/word%2==std::get<1>(ids)%value.shape[1]/word;
            });
        const I ready=s.cursor;
        I complete=ready;
        for(I col=0; col<2; ++col) {
          V ix,pos;
          for(size_t i=0;i<kv.second.second.size();++i) {
            const I index=kv.second.second[i];
            if(index%value.shape[1]/word!=col)continue;
            ix.push_back(kv.second.first[i]);
            pos.push_back(index);
          }
          if(ix.empty())continue;
          auto ingress=s.change(dest,J{{"hemisphere",(col^reader) ? "west":"east"}});
          if(independent)s.cursor=ready;
          move(source,ingress,producer.shape,value.shape,ix,pos);
          complete=std::max(complete,s.cursor);
        }
        s.cursor=complete;
      } else {
        // A striped projection has just one owner per word. Its mirrored
        // row-chain staging can tap the inward SR on the way to the peer.
        // The packed copy still checks each byte plane's direction,
        // complete words, matched formats and disjoint queues.
        llvm::SaveAndRestore<bool> restoreTap(s.consumerMulticast);
        const auto policy=planner.policies.getAs<mlir::BoolAttr>("ftlpu.passive_sr_multicast");
        if ((!policy || policy.getValue()) && consumer && consumer->function &&
            consumer->function->hasAttr("ftlpu.row_chain_planes") &&
            consumer->pairedColumnReader>=0 && consumer->inputs.size()==2 &&
            port.second>=0 && port.second<2 && &value==&consumer->inputs[port.second] &&
            value.dtype=="bf16" && value.shape.size()==2 && value.shape[1]==2*word &&
            text(source,"kind")=="fp16_hemisphere_pair_planar" &&
            text(source,"hemisphere")=="both" && text(dest,"kind")=="fp16_pair_planar" &&
            text(dest,"hemisphere")=="both" && !dest.get("native_read_home") &&
            !dest.get("planar_read") && !dest.get("storage_offset") &&
            !dest.get("storage_shape") && !s.deferTransportDrains && !s.pendingTransportDrain &&
            s.concurrentTransportStreams.empty() && !s.pairedBroadcast)
          s.consumerMulticast=true;
        llvm::SaveAndRestore<bool> permit(maySharePeer);
        llvm::SaveAndRestore<I> restoreStart(sharedStart,I(-1));
        maySharePeer=s.consumerMulticast && consumer && port.first==transportNode &&
            port.second==1 && consumer->pairedColumnReader>=0 &&
            consumer->inputs.size()==2 && consumer->parallel<0 &&
            consumer->function && consumer->function->hasAttr("ftlpu.row_chain_planes") &&
            !consumer->projectionConvReady && !consumer->projectionVectorMember &&
            !consumer->deviceTaskDrain && !consumer->residentAttention &&
            value.dtype=="bf16" && value.shape==V{word/2,word*2} &&
            segments.size()==1 && kv.first.first<transportNode-1 &&
            text(source,"kind")=="fp16_hemisphere_pair_planar" &&
            text(dest,"kind")=="fp16_pair_planar" && text(dest,"hemisphere")=="both";
        move(source, dest, producer.shape,
             value.shape, kv.second.first, kv.second.second);
        if(sharedStart>=0)begin=sharedStart;
      }
      if(s.cursor>begin) s.emit("timeline",J{{"name", "mem_materialize."+planner.nodes[kv.first.first].name},
          {"start",begin},{"end",s.cursor}});
      // A large concatenation may require many independent scalar-to-vector
      // packing programs. At a caller-proven serialized boundary, retain the
      // final destination and reload iMEM between complete producer domains.
      // This adds no tensor copy and never cuts an executing ICU instruction.
      if (allowSerialDrains && segments.size() > 1 && s.cursor > begin) {
        s.cursor += 96;
        s.emit("timeline", J{{"name", "imem.drain.materialize." +
            std::to_string(kv.first.first) + "." + std::to_string(s.cursor)},
            {"start", s.cursor - 1}, {"end", s.cursor}});
        s.cursor += 96;
      }
    }
  }
