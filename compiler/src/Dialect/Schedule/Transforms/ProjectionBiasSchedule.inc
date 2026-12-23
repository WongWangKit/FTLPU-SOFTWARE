// A forward FP32 add drains two beats on the opposite hemisphere. Preserve
// both beats, then round on ingress to the BF16 bypass. The second crossing
// places the final BF16 word on the same side as the original accumulator.
void emitResidentProjectionBias(I ni,I block,I segment,bool paired) {
  auto &node=planner.nodes[ni];
  const auto &blocks=projectionBiasSources.at(ni);
  const auto &run=blocks[block][segment];
  auto scratch=node.workspaces.at(0);
  const auto &target=s.target;
  namespace hw=fc::target;
  using End=hw::StreamEndpoint;
  using Dir=hw::StreamDirection;
  const I capacity=std::min<I>(1023,target.memory().words_per_bank);
  for (I offset=0;offset<run.count;offset+=capacity) {
    const I count=std::min(capacity,run.count-offset);
    for (bool convert : {false,true}) {
      ftlpu::VxmCommand command;
      auto &resident=command.resident;
      resident.count=count;
      resident.interval=1;
      resident.output_each=true;
      auto &cfg=resident.config;
      cfg.global.compute=convert?ftlpu::rtl::Format::Bf16:ftlpu::rtl::Format::Fp32;
      cfg.global.lhs=ftlpu::rtl::Format::Fp32;
      cfg.global.lhs_bits=1;
      cfg.global.rhs=convert?ftlpu::rtl::Format::Bf16:ftlpu::rtl::Format::Fp32;
      cfg.global.rhs_bits=!convert;
      cfg.global.chain=0;
      const I length=2u<<cfg.global.chain;
      std::fill_n(cfg.active.begin(),length,true);
      // A BF16 ingress conversion bypasses both ALUs with a bound zero immediate.
      cfg.words[0]=convert ? 32u : static_cast<unsigned>(ftlpu::rtl::VxmOperation::Add);
      if (convert) command.immediate[0]=0u;
      const auto [input,latency,ii,frame]=fc::schedule::residentVectorTiming(
          target,count,length,true,false,false);
      fc::schedule::emitResidentDomain(s.b,s.loc,command,1,frame,s.cursor);
      for (I side=0;side<2;++side) {
        const I original=convert?1-side:side;
        const I which=block+(paired && original!=run.side);
        const auto &part=blocks[which][segment];
        auto transfer=[&](mlir::DictionaryAttr home,bool read,I planes,I start,I stream,I stride) {
          const I physical=read?side:1-side;
          home=s.change(home,J{{"hemisphere",physical?"west":"east"}});
          for (I byte=0;byte<planes;++byte) {
            const I delay=target.transport_latency(read?End::Mem:End::VxmResult,
                read?End::VxmInput:End::Mem,read?Dir::West:Dir::East,slices(home)[byte]).value();
            s.mem(s.cursor+input+byte/2+(read?-delay:latency+delay),home,byte,
                  read?"read":"write",start,stream+byte%2,{count,1,1},{stride,0,0},{ii,1,1});
          }
        };
        // NVX1 chain zero has two two-byte input ports and a two-byte drain.
        const I src=32+side*16,dst=side*8;
        if (!convert) {
          transfer(part.home,true,4,part.address+offset,src,1);
          transfer(node.in[0],true,4,field(node.in[0],"base_row")+node.biasWordOffset+which,src+2,0);
          transfer(scratch,false,4,field(scratch,"base_row"),dst,1);
        } else {
          transfer(scratch,true,4,field(scratch,"base_row"),src,1);
          if (paired || original==run.side) {
            auto dest=node.out[which];
            transfer(dest,false,2,field(dest,"base_row")+run.row+offset,dst,1);
          }
        }
      }
      s.cursor+=frame;
    }
  }
}

void emitProjectionBias(I ni) {
  auto &node = planner.nodes[ni];
  const auto &blocks = projectionBiasSources.at(ni);
  const I begin = s.cursor;
  for (I block = 0; block < I(blocks.size()); ++block) {
    const bool paired =
        block + 1 < I(blocks.size()) &&
        blocks[block].size() == blocks[block + 1].size() &&
        std::equal(blocks[block].begin(), blocks[block].end(),
                   blocks[block + 1].begin(), [](const auto &a, const auto &b) {
                     return a.side != b.side && a.row == b.row &&
                            a.count == b.count;
                   });
    for (size_t segment = 0; segment < blocks[block].size(); ++segment) {
      emitResidentProjectionBias(ni,block,segment,paired);
    }
    if (paired)
      ++block;
  }
  s.emit("timeline",
         J{{"name", node.name}, {"start", begin}, {"end", s.cursor}});
  nodeRanges.push_back(J{{"node", ni},
                         {"name", node.name},
                         {"start", begin},
                         {"end", s.cursor},
                         {"accumulator", "fp32"},
                         {"bias_add_output", "bf16_rne"},
                         {"source", "native_projection_words"}});
}
