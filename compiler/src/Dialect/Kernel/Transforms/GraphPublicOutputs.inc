  void bindPublicOutputs(const std::map<I,Static> &returnedInputs,
                         mlir::func::FuncOp suppliedTensor) {
    // Public gathers start after the final tile drains. Reconstruct its live
    // set before assigning any egress rows, then restore the tile live set.
    auto tileLive=live;
    for (auto it=live.begin(); it!=live.end();) {
      auto end=last.find(it->first);
      if (end==last.end() || end->second<I(planner.nodes.size())) it=live.erase(it);
      else ++it;
    }
    bool usedTxHome=false;
    // Export complete physical token halves as matrices. A sliced/permuted
    // logical row uses the same planar binding ABI with its actual word stride.
    const auto partitionedOutputPieces=[&](const Tensor &value)->mlir::DictionaryAttr {
      if((value.dtype!="bf16" && value.dtype!="f32") || value.refs.empty() ||
          I(value.refs.size())!=value.size())return {};
      const I lanes=s.target.memory().bytes_per_word;
      llvm::SmallVector<mlir::Attribute> pieces;
      std::set<std::tuple<I,I,I,I>> used;
      for(I at=0;at<value.size();) {
        const auto ref=value.refs[at];
        const auto found=cache.find({ref.node,ref.output});
        if(ref.node<0 || found==cache.end())return {};
        auto p=found->second;
        const auto kind=text(p,"kind");
        const auto &part=planner.nodes[ref.node].outputs[ref.output];
        if((kind!="token_partition_planar" && kind!="token_partition_east_first_planar") ||
            text(p,"hemisphere")!="both" || p.get("dense_attention_role") || p.get("storage_shape") ||
            p.get("storage_offset") || p.get("planar_read") || field(p,"bank_tile_rows") ||
            field(p,"address_stride")!=1 || slices(p).size()!=size_t(value.bytes()) ||
            part.dtype!=value.dtype || part.shape.size()!=2 || ref.index<0 || ref.index>=part.size()) return {};
        const I rows=part.shape[0],columns=part.shape[1],row=ref.index/columns,col=ref.index%columns;
        if(col%lanes)return {};
        const auto owners=p.getAs<mlir::ArrayAttr>("partition_row_sides");
        const auto indices=p.getAs<mlir::ArrayAttr>("partition_row_indices");
        I height=owners?field(p,"partition_storage_rows"):(rows+1)/2;
        if(height<=0 || height>rows || bool(owners)!=bool(indices) ||
            (owners && (I(owners.size())!=rows || I(indices.size())!=rows)))return {};
        const auto physical=[&](I r)->std::pair<I,I> {
          if(owners)return {llvm::cast<mlir::IntegerAttr>(owners[r]).getInt(),
                            llvm::cast<mlir::IntegerAttr>(indices[r]).getInt()};
          return {(r<height)!=(kind=="token_partition_east_first_planar"),r%height};
        };
        auto [side,local]=physical(row);
        if(side<0 || side>1 || local<0 || local>=height)return {};
        const I physicalStart=local;
        if(auto stripes=scaleStripes.find(ref.node);stripes!=scaleStripes.end()) {
          height/=I(stripes->second.size());
          p=stripes->second.at(local/height);
          local%=height;
        }
        const I bank=field(p,"bank");
        const auto consecutive=[&](I delta) {
          if(at+delta>=value.size())return false;
          const auto next=value.refs[at+delta];
          return next.node==ref.node && next.output==ref.output && next.index==ref.index+delta;
        };
        I count=1;
        while(col+count<columns && consecutive(count))++count;
        bool full=col==0 && count==columns && local==0 && row+height<=rows &&
            height*columns<=value.size()-at;
        for(I j=1;full && j<height;++j)full=physical(row+j)==std::make_pair(side,physicalStart+j);
        for(I j=count;full && j<height*columns;++j)full=consecutive(j);
        const I width=full?columns:count, pieceRows=full?height:1;
        if(full)count=pieceRows*width;
        const I words=pieceRows*((width+lanes-1)/lanes);
        const I offset=(col/lanes)*height+local,stride=full?1:height;
        const I base=field(p,"base_row")+offset,lastOffset=offset+(words-1)*stride;
        if(base<0 || lastOffset>=field(p,"instruction_count") ||
            field(p,"base_row")+lastOffset>=s.target.memory().words_per_bank)return {};
        for(I slice:slices(p))for(I word=0;word<words;++word)
          if(!used.emplace(side,slice,bank,base+word*stride).second)return {};
        auto piece=s.placement(value.bytes()==4?"fp32_quad_planar":"fp16_pair_planar",
            slices(p),side?"west":"east",bank,base,words);
        pieces.push_back(s.change(piece,J{{"address_stride",stride},{"storage_shape",s.array({pieceRows,width})}}));
        at+=count;
      }
      if(pieces.empty() || pieces.size()>1048576)return {};
      mlir::NamedAttrList attrs(llvm::cast<mlir::DictionaryAttr>(pieces.front()));
      attrs.erase("storage_shape");
      attrs.set("output_pieces",s.b.getArrayAttr(pieces));
      return attrs.getDictionary(&s.context);
    };
    auto selectOutputHome=[&](I i,bool preferTx)->OutputHome {
      auto value = finals[i];
      if (auto home=videoHistoryHome(value)) return {home,value.shape,false};
      if (auto arg = returnedInputs.find(i); arg != returnedInputs.end())
        return {arg->second.p,value.shape,false};
      if (value.refs.empty())
        throw std::runtime_error("graph output has no input binding or producer");
      bool identity = true;
      auto first = value.refs[0];
      const bool persistentKeyPrefix = planner.persistentAttentionOutputs.count(i);
      for (I j = 0; j < I(value.refs.size()); ++j)
        identity &= value.refs[j].node == first.node &&
                    value.refs[j].output == first.output &&
                    value.refs[j].index == j;
      // Keep the ordinary logical [M,4T] result. Each row is two
      // consecutive hemisphere pairs, residing on opposite bank queues.
      if (identity && !persistentKeyPrefix && first.node>=0 && value.dtype=="bf16" &&
          cache.count({first.node,first.output})) {
        auto home=cache.at({first.node,first.output});
        const I rows=field(home,"bank_tile_rows");
        if (rows && text(home,"kind")=="fp16_hemisphere_pair_planar") {
          const I cols=2*s.target.throughput().mxm_rows;
          if (value.shape!=V{rows,2*cols} || field(home,"instruction_count")!=2*rows ||
              field(home,"address_stride")!=1 || text(home,"hemisphere")!="both")
            throw GraphSramAllocationFailure("invalid bank-striped public projection shape");
          mlir::NamedAttrList attrs(home);
          attrs.erase("bank_tile_rows");
          auto base=attrs.getDictionary(&s.context);
          llvm::SmallVector<mlir::Attribute> pieces;
          for(I row=0;row<rows;++row) for(I group=0;group<2;++group)
            pieces.push_back(s.change(base,J{{"storage_shape",s.array({1,cols})},
                {"instruction_count",1},{"bank",field(home,"bank")^group},
                {"base_row",field(home,"base_row")+group*rows+row}}));
          attrs.set("output_pieces",s.b.getArrayAttr(pieces));
          return {attrs.getDictionary(&s.context),value.shape,false};
        }
      }
      // Consecutive N pages already form one native hemisphere-pair matrix:
      // every N64 advances the physical row by M on each hemisphere. Prove
      // that address/lane/hemisphere map before exporting the logical concat;
      // do not gather projection pages just to construct a diagnostic output.
      if(auto native=contiguousPairView(value))return {native,value.shape,false};
      if(auto pieces=flashOutputPieces(value))return {pieces,value.shape,false};
      // Interleaved complete four-word groups already occupy matching native
      // distributed allocations. Export their physical halves, not a gathered
      // planar archive. Validate every logical element before selecting this ABI.
      if(!identity && value.dtype=="bf16" && value.shape.size()==2 && value.shape[1]%256==0) {
        const I columns=value.shape[1], local=columns/2;
        auto even=value.refs[0], odd=value.refs[128];
        auto ep=cache.at({even.node,even.output}), wp=cache.at({odd.node,odd.output});
        bool direct=text(ep,"kind")=="fp16_mxm_distributed_16" && text(wp,"kind")==text(ep,"kind")
            && text(ep,"hemisphere")=="east" && text(wp,"hemisphere")=="west"
            && s.change(ep,J{{"hemisphere","west"}})==wp
            && planner.nodes[even.node].outputs[even.output].shape==V({value.shape[0],local})
            && planner.nodes[odd.node].outputs[odd.output].shape==V({value.shape[0],local});
        for(I j=0;direct && j<value.size();++j) {
          const I c=j%columns; const auto owner=(c/128)%2 ? odd : even;
          const auto ref=value.refs[j];
          direct=ref.node==owner.node && ref.output==owner.output
              && ref.index==(j/columns)*local+(c/256)*128+c%128;
        }
        if(direct) {
          auto p=s.change(ep,J{{"kind","fp16_mxm_compact_block4_partition_distributed_16"},{"hemisphere","both"}});
          return {p,value.shape,false};
        }
      }
      // A prefix of a padded native tile is not the complete storage tensor.
      // Export only the requested live rows, not its unused physical lanes.
      if (identity)
        identity = value.size() == planner.nodes[first.node].outputs[first.output].size();
      // The binary token-partition layout encodes two canonical half orders.
      // An explicit row map must be proven by physical pieces, even if its
      // tensor references are an identity view of a single producer.
      if(identity && cache.at({first.node,first.output}).get("partition_row_sides"))identity=false;
      if(!identity)
        if(auto pieces=partitionedOutputPieces(value))return {pieces,value.shape,false};
      // A column concat or a partial RoPE result is a view of live planar
      // producers. C2C can read those addresses directly. Describe complete
      // logical row runs with the existing strided output-piece ABI; do not
      // construct an on-chip archive just for host validation. This is only
      // an output binding, never a replacement for a consumer layout.
      if (!persistentKeyPrefix && !identity && (value.dtype=="bf16" || value.dtype=="f32")) {
        // A saved single-side Tensor keeps its old peer copies. The final
        // physical result check below still verifies every bound address.
        const auto useOwners = [&]() {
          if(value.dtype!="bf16" || value.shape.size()!=2 || finals.size()!=1 ||
             externalOutputs.size()!=1 || value.refs.empty() || pairedSumRounds.empty())
            return false;
          if(suppliedTensor) {
            bool east=false,west=false;
            for(auto result:suppliedTensor.getOps<fc::tensor::BoundResultViewOp>()) {
              auto home=result->getAttrOfType<mlir::DictionaryAttr>("export_placement");
              if(!home)return false;
              auto list=home.getAs<mlir::ArrayAttr>("output_pieces");
              if(!list)return false;
              for(auto attr:list) {
                auto piece=llvm::dyn_cast<mlir::DictionaryAttr>(attr);
                if(!piece)return false;
                auto side=piece.getAs<mlir::StringAttr>("hemisphere");
                if(!side)return false;
                east|=side.getValue()=="east";
                west|=side.getValue()=="west";
              }
            }
            if(!east || !west)return false;
          }
          for(Key key:value.refs.producers()) {
            if(key.second!=0 || !pairedSumRounds.count(key.first) ||
               consumersByValue.count(key) || retainedOutputHomes.count(key) ||
               !last.count(key) || last.at(key)<I(planner.nodes.size()) ||
               !cache.count(key))return false;
            const auto &node=planner.nodes.at(key.first);
            if(!node.function || !node.replicateColumns || node.outputs.size()!=1 ||
               node.pairedColumnReader<0 || node.pairedColumnReader>1 ||
               node.materializedView || node.deviceTaskDrain || node.parallel>=0 ||
               node.activationWindow>=0 || node.function->hasAttr("ftlpu.imem_drain_after"))
              return false;
            const auto &part=node.outputs.front();
            auto home=cache.at(key);
            const I word=s.target.memory().bytes_per_word;
            if(part.dtype!="bf16" || part.shape.size()!=2 || part.shape[1]!=2*word ||
               part.shape[0]<=0 || node.out.at(0)!=home ||
               text(home,"hemisphere")!="both" || text(home,"kind")!="fp16_pair_planar" ||
               slices(home).size()!=2 || home.get("partition_row_sides") ||
               field(home,"instruction_count")!=2*part.shape[0] ||
               field(home,"address_stride")!=1 || field(home,"bank_tile_rows") ||
               home.get("storage_shape") || home.get("storage_offset") ||
               home.get("planar_read") || home.get("native_read_home"))return false;
          }
          return true;
        }();
        bool haveEast=false,haveWest=false;
        llvm::SmallVector<mlir::Attribute> pieces;
        mlir::DictionaryAttr firstPlacement;
        std::set<std::tuple<I,I,I,I>> physicalRows;
        bool direct=!value.refs.empty();
        I at=0;
        while(direct && at<value.size()) {
          const auto ref=value.refs[at];
          auto found=cache.find({ref.node,ref.output});
          if(ref.node<0 || found==cache.end()) {direct=false;break;}
          auto p=found->second;
          const auto &part=planner.nodes[ref.node].outputs[ref.output];
          const auto kind=text(p,"kind");
          // A logical update may mix partial planar producers (e.g. RoPE)
          // with complete striped ingress regions. Preserve the latter's
          // native geometry instead of gathering the complete result.
          const auto side=text(p,"hemisphere");
          const I stripe=(side=="both"?4:2)*s.target.memory().bytes_per_word;
          if(ref.index==0 && value.dtype=="bf16" && part.dtype==value.dtype &&
             kind=="fp16_pair_planar" && slices(p).size()==4 &&
             (side=="both" || side=="east" || side=="west") &&
             part.shape.size()==2 && part.shape[1]%stripe==0 &&
             !p.get("storage_shape") && !p.get("storage_offset") && !p.get("dense_attention_role") &&
             !field(p,"bank_tile_rows") && field(p,"address_stride")==1 &&
             part.size()>0 && part.size()<=value.size()-at &&
             field(p,"instruction_count")==part.size()/stripe) {
            for(I j=0;j<part.size() && direct;++j) {
              const auto &next=value.refs[at+j];
              direct=next.node==ref.node && next.output==ref.output && next.index==j;
            }
            for(I h=0;h<2 && direct;++h)if(side=="both" || h==I(side=="west"))
              for(I slice:slices(p))for(I j=0;j<field(p,"instruction_count");++j)
                direct &= physicalRows.emplace(h,slice,field(p,"bank"),field(p,"base_row")+j).second;
            if(!direct)break;
            if(!firstPlacement)firstPlacement=p;
            pieces.push_back(s.change(p,J{{"storage_shape",s.array(part.shape)}}));
            at+=part.size();
            continue;
          }
          bool paired=kind=="fp16_hemisphere_pair_planar" || kind=="fp32_hemisphere_pair_planar";
        // A resident N band alternates banks for consecutive pairs of
        // output words. Split the diagnostic view before resolving a
        // stripe, preserving the original row stride and cropped tail.
        const I bankRows=field(p,"bank_tile_rows");
        const bool bankPair=bankRows && paired && value.dtype=="bf16" &&
            (planner.nodes[ref.node].residentWaveHead>=0 || (planner.exposeValueProjection && i==2 &&
             residentPageRoute(planner.nodes[ref.node]))) && part.shape.size()==2 &&
            part.shape[0]==bankRows && part.shape[1]==4*s.target.memory().bytes_per_word &&
            field(p,"instruction_count")==2*bankRows;
          direct=(!p.get("dense_attention_role") || !llvm::StringRef(text(p,"dense_attention_role")).starts_with("flash_")) && part.dtype==value.dtype && part.shape.size()==2 &&
              slices(p).size()==size_t(value.bytes()) &&
              (paired || kind=="fp16_pair_planar" || kind=="fp32_quad_planar") &&
              !p.get("storage_shape") && (!bankRows || bankPair) &&
              field(p,"address_stride")==1 && ref.index>=0 && ref.index<part.size();
          if(!direct)break;
          const I rows=part.shape[0],columns=part.shape[1];
          const I lanes=s.target.memory().bytes_per_word;
          const I nativeGroup=lanes*(paired?2:1);
          I group=nativeGroup;
          const I column=ref.index%columns,row=ref.index/columns;
          direct=column%lanes==0 && (!paired || (columns%nativeGroup==0 && text(p,"hemisphere")=="both"));
          I count=1;
          while(direct && at+count<value.size() && column+count<columns) {
            const auto next=value.refs[at+count];
            if(next.node!=ref.node || next.output!=ref.output || next.index!=ref.index+count)break;
            ++count;
          }
          if(!direct) break;
          // A logical channel permutation may export only one N32 word of a
          // native N64 pair here. C2C already supports that single-fabric
          // planar binding. Keep bilateral pieces for complete adjacent pairs.
          if(bankPair) {
          count=std::min(count,nativeGroup-column%nativeGroup);
          mlir::NamedAttrList attrs(p);
          attrs.erase("bank_tile_rows");
          attrs.set("bank",s.b.getI64IntegerAttr(field(p,"bank")^(column/nativeGroup)));
          p=attrs.getDictionary(&s.context);
        }
        if(paired && (column%nativeGroup || count<nativeGroup)) {
            count=std::min(count,lanes);
            p=s.change(p,J{{"kind",value.bytes()==2?"fp16_pair_planar":"fp32_quad_planar"},
                           {"hemisphere",(column/lanes)%2?"west":"east"}});
            group=lanes;
            paired=false;
          } else if(paired)count=count/nativeGroup*nativeGroup;
          I offset=column/nativeGroup*rows+row;
          if(useOwners) {
            if(terminalBands.count(ref.node) && row>=rows/4) {
              auto band=terminalBand(ref.node,row);
              p=band.first;
              offset=band.second;
            }
            // The two columns are stored at distinct row offsets even
            // though only one hemisphere has computed each column.
            count=std::min(count,lanes);
            const bool west=column/lanes==planner.nodes[ref.node].pairedColumnReader;
            haveEast|=!west;
            haveWest|=west;
            p=s.change(p,J{{"hemisphere",west?"west":"east"}});
          }
          const I wordsInRun=(count+group-1)/group;
          const I base=field(p,"base_row")+offset;
          if(base+(wordsInRun-1)*rows>=s.target.memory().words_per_bank) {direct=false;break;}
          // Output pieces must not alias within one logical result. A
          // broadcast/repeated view still needs its normal materialization.
          for(I h=0;h<2;++h) if(paired || h==I(text(p,"hemisphere")!="east"))
            for(I slice:slices(p))for(I word=0;word<wordsInRun;++word)
              direct &= physicalRows.emplace(h,slice,field(p,"bank"),base+word*rows).second;
          if(!direct)break;
          p=s.change(p,J{{"base_row",base},{"instruction_count",wordsInRun},
              {"address_stride",useOwners?I(1):rows},{"storage_shape",s.array({1,count})}});
          if(!paired && text(p,"hemisphere")=="both")p=s.change(p,J{{"hemisphere","west"}});
          if(!firstPlacement)firstPlacement=p;
          // Adjacent logical words from one producer form one strided C2C
          // piece. Do not emit a separate diagnostic binding for every row.
          bool merged=false;
          // Each owner-specific piece names one word on its actual side.
          if(!useOwners && !pieces.empty()) {
            auto prior=llvm::cast<mlir::DictionaryAttr>(pieces.back());
            const I words=field(prior,"instruction_count"),more=count/group;
            const I stride=words==1?base-field(prior,"base_row"):field(prior,"address_stride");
            if(count%group==0 && prior.getAs<mlir::ArrayAttr>("storage_shape") &&
               llvm::cast<mlir::IntegerAttr>(prior.getAs<mlir::ArrayAttr>("storage_shape")[1]).getInt()==words*group &&
               stride>0 && text(prior,"kind")==text(p,"kind") &&
               text(prior,"hemisphere")==text(p,"hemisphere") && slices(prior)==slices(p) &&
               field(prior,"bank")==field(p,"bank") &&
               base==field(prior,"base_row")+words*stride && (more==1 || rows==stride)) {
              pieces.back()=s.change(prior,J{{"instruction_count",words+more},{"address_stride",stride},
                  {"storage_shape",s.array({1,(words+more)*group})}});
              merged=true;
            }
          }
          if(!merged)pieces.push_back(p);
          at+=count;
        }
        if(direct && at==value.size() && !pieces.empty() && pieces.size()<=1048576 &&
           (!useOwners || (haveEast && haveWest))) {
          if(useOwners)
            for(Key key:value.refs.producers())localPageExports.insert(key.first);
          auto attrs=mlir::NamedAttrList(firstPlacement.getValue());
          attrs.erase("storage_shape");
          attrs.set("output_pieces",s.b.getArrayAttr(pieces));
          return {attrs.getDictionary(&s.context),value.shape,false};
        }
      }
      // A concatenation of complete native tensors can be exported directly
      // from its producer addresses. C2C packs each piece into the logical
      // output in order, after all consumers have completed.
      auto nativePieces = planner.policies.getAs<mlir::BoolAttr>("ftlpu.native_output_pieces");
      const bool planarDensePieces = !value.refs.empty() && llvm::all_of(value.refs,[&](const Ref &ref) {
        auto found=cache.find({ref.node,ref.output});
        return found!=cache.end() && found->second.get("dense_attention_role") && text(found->second,"dense_attention_role")=="context"
            && text(found->second,"kind")=="fp16_pair_planar";
      });
      if ((persistentKeyPrefix || (!identity && ((nativePieces && nativePieces.getValue()) || planarDensePieces))) &&
          (value.dtype == "f32" || value.dtype == "bf16")) {
        llvm::SmallVector<mlir::Attribute> pieces;
        mlir::DictionaryAttr firstPlacement;
        bool direct = true;
        I offset = 0;
        while (direct && offset < value.size()) {
          const auto ref = value.refs[offset];
          auto found = cache.find({ref.node,ref.output});
          if (ref.node < 0 || found == cache.end()) { direct = false; break; }
          auto p = found->second;
          const auto &part = planner.nodes[ref.node].outputs[ref.output];
          const auto kind = text(p,"kind");
          // Two byte-plane pairs stripe complete BF16 words within a side.
          // A dual-side stripe additionally alternates feature words across
          // hemispheres; both are needed during egress.
          const auto side = text(p,"hemisphere");
          const I stripeWidth = (side=="both" ? 4 : 2)*s.target.memory().bytes_per_word;
          const bool stripedBf16 = value.dtype=="bf16" && part.dtype==value.dtype &&
              kind=="fp16_pair_planar" && slices(p).size()==4 &&
              (side=="east" || side=="west" || side=="both") &&
              field(p,"address_stride")==1 && !p.get("storage_offset") &&
              part.shape.size()==2 && part.shape[1]%stripeWidth==0 &&
              field(p,"instruction_count")==part.size()/stripeWidth;
          direct = (!p.get("dense_attention_role") || text(p,"dense_attention_role")=="context") && (kind == "fp32_quad_planar" || kind == "fp16_pair_planar") &&
              (slices(p).size() == size_t(value.bytes()) || stripedBf16) && part.shape.size() == 2 &&
              !p.get("storage_shape") && !field(p,"bank_tile_rows") &&
              part.size() > 0 && part.size() <= value.size()-offset;
          for (I j = 0; direct && j < part.size(); ++j) {
            const auto item = value.refs[offset+j];
            direct = item.node == ref.node && item.output == ref.output && item.index == j;
          }
          if (!direct) break;
          if (side == "both" && !stripedBf16) p = s.change(p,J{{"hemisphere","west"}});
          for (auto attr : pieces) {
            auto prior = llvm::cast<mlir::DictionaryAttr>(attr);
            if (overlap(prior,p) && field(prior,"base_row") < field(p,"base_row")+field(p,"instruction_count") &&
                field(p,"base_row") < field(prior,"base_row")+field(prior,"instruction_count"))
              direct = false;
          }
          if (!firstPlacement) firstPlacement = p;
          pieces.push_back(s.change(p,J{{"storage_shape",s.array(part.shape)}}));
          offset += part.size();
        }
        if (direct && (pieces.size() > 1 || (persistentKeyPrefix && !pieces.empty()))) {
          auto attrs = mlir::NamedAttrList(firstPlacement.getValue());
          attrs.set("output_pieces",s.b.getArrayAttr(pieces));
          return {attrs.getDictionary(&s.context),value.shape,false};
        }
        if (persistentKeyPrefix)
          throw std::runtime_error("packed attention cache prefix requires complete native producer pieces");
      }
      // A concatenation of matching physical token partitions is only a
      // logical view. Export the native row-partition layout without FU copies.
      if (!identity && value.shape.size() == 2 && value.shape[0] >= 2
          && first.node >= 0 && cache.count({first.node, first.output})) {
        const I half = (value.shape[0] + 1) / 2, width = value.shape[1];
        const auto right = value.refs[half * width];
        auto leftP = cache.at({first.node, first.output});
        auto rightIt = cache.find({right.node, right.output});
        auto rightP = rightIt == cache.end() ? mlir::DictionaryAttr{} : rightIt->second;
        bool partitioned = rightP && right.node >= 0 && text(leftP,"kind") == "fp32_quad_planar"
            && text(rightP,"kind") == "fp32_quad_planar"
            && text(leftP,"hemisphere") == "west" && text(rightP,"hemisphere") == "east"
            && slices(leftP) == slices(rightP) && field(leftP,"base_row") == field(rightP,"base_row")
            && field(leftP,"bank") == field(rightP,"bank")
            && planner.nodes[first.node].parallel >= 0
            && planner.nodes[first.node].parallel == planner.nodes[right.node].parallel;
        for (I j = 0; partitioned && j < value.size(); ++j) {
          const auto ref = value.refs[j], owner = j < half * width ? first : right;
          partitioned = ref.node == owner.node && ref.output == owner.output
              && ref.index == j % (half * width);
        }
        if (partitioned) {
          auto p = s.change(leftP, J{{"kind", "token_partition_planar"}, {"hemisphere", "both"}});
          return {p,value.shape,false};
        }
      }
      // Export a linear tensor view from its actual storage geometry. Runtime
      // already unpacks native distributed matrices, so no FU copy is needed
      // merely to present a flat tensor to the caller.
      if (identity) {
        auto native = cache.at({first.node, first.output});
        const auto kind = text(native, "kind");
        const bool externalPlanar = scalar(native) || kind == "token_partition_planar"
            || kind == "token_partition_east_first_planar" ||
            (kind == "fp16_pair_planar" && slices(native).size() == 2) ||
            kind == "fp32_quad_planar" ||
            kind == "fp16_mxm_distributed_16" ||
            kind == "fp16_mxm_block4_partition_distributed_16" ||
            kind == "fp16_vxm_distributed_16";
        if (!externalPlanar || (native.get("dense_attention_role") && llvm::StringRef(text(native,"dense_attention_role")).starts_with("flash_")))
          identity = false;
      }
      // A narrow logical matrix need not consume a whole MEM row per scalar
      // during diagnostic gathering. Pack its flat order into full vectors;
      // the public logical shape remains in finals and output coverage.
      if(!identity && value.shape.back()%32 && value.size()%32==0)
        value.shape={1,value.size()};
      mlir::DictionaryAttr finalPrototype;
      if (!identity && value.dtype == "bf16"
          && value.size()/s.target.memory().bytes_per_word > s.target.memory().sram_depth_rows
          && value.shape.back() % (4*s.target.memory().bytes_per_word) == 0)
        finalPrototype = s.placement("fp16_pair_planar", {16,17,18,19}, "both", 1, 0,
            value.size()/(4*s.target.memory().bytes_per_word));
      const bool packedPieces = !identity && llvm::all_of(value.refs, [&](const auto &ref) {
        const auto kind = text(cache.at({ref.node, ref.output}), "kind");
        return kind == "fp16_pair_planar" || kind == "fp32_quad_planar";
      });
      mlir::DictionaryAttr p;
      if(identity)p=cache.at({first.node,first.output});
      else {
        // Only re-place an output that already needs gathering. A direct
        // producer binding costs no archive copy and keeps its exact layout.
        if(preferTx && packedPieces && !finalPrototype) {
          std::set<Key> producers;
          for(const auto& ref:value.refs)producers.insert({ref.node,ref.output});
          std::vector<mlir::DictionaryAttr> sources;
          const size_t planes=value.dtype=="f32"?4:2;
          for(auto producer:producers) {
            auto home=cache.at(producer);
            if(slices(home).size()!=planes || field(home,"bank_tile_rows")) {
              sources.clear();break;
            }
            sources.push_back(home);
          }
          if(!sources.empty()) {
            try {
              p=allocate({-3,i},value,"west",1,{}, {},sources);
              usedTxHome=true;
            }
            catch(const GraphSramAllocationFailure&) {
              // No direct-copy destination fits. Preserve the original plan.
            }
          }
        }
        if(!p)p=allocate({-3,i},value,"west",packedPieces?1:-1,finalPrototype);
      }
      V exportedShape=value.shape;
      if (identity) {
        exportedShape=planner.nodes[first.node].outputs[first.output].shape;
        if (auto shape = p.getAs<mlir::ArrayAttr>("storage_shape")) {
          exportedShape.clear();
          for (auto d : shape) exportedShape.push_back(llvm::cast<mlir::IntegerAttr>(d).getInt());
        }
      }
      return {p,std::move(exportedShape),!identity};
    };
    // All exported buffers coexist through HostOutput. An earlier small
    // TX-optimized home can fragment the only legal run for a later large
    // tensor. Choose the complete set before emitting the first copy.
    outputHomes.resize(finals.size());
    // Export homes coexist until HostOutput. Avoid a default-inserted zero
    // lifetime when a later gather consults an earlier final allocation.
    for(I i:externalOutputs)last[{-3,i}]=planner.nodes.size();
    try {
      for(I i:externalOutputs)outputHomes[i]=selectOutputHome(i,true);
    } catch(const GraphSramAllocationFailure &) {
      if(!usedTxHome)throw;
      for(I i=0;i<I(finals.size());++i) {
        cache.erase({-3,i});
        live.erase({-3,i});
      }
      for(I i:externalOutputs)outputHomes[i]=selectOutputHome(i,false);
    }
    live=std::move(tileLive);
  }

  // Decide only after allocation, before publishing or verifying a Tensor.
  // The two adjacent scratch reservations must already abut at the same
  // physical rows. Never extend a lease through an unallocated interval.
