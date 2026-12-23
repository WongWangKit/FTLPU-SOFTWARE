void emitPairedProjectionSum(I ni) {
  auto &node=planner.nodes[ni];
  const auto &pairs=pairedSumInputs.at(ni);
  const I rows=node.outputs.front().shape[0], total=I(pairs.size())*rows;
  if (node.outputs.front().dtype!="f32")
    throw GraphPairedSumRetry("narrow page sums need an explicit RNE frame");
  const I start=s.cursor, word=s.target.memory().bytes_per_word;
  using End=fc::target::StreamEndpoint;
  using Dir=fc::target::StreamDirection;
  // Both input ports use two successive SR beats per FP32 word.
  // Each frame retires before the next configuration is accepted.
  I group=0;
  for (I i=0;i<I(node.out.size());++i) {
    const I groups=node.outputs[i].shape[1]/(2*word);
    for (I col=0;col<groups;++col,++group) {
      for (I first=0;first<rows;first+=1023) {
        const I n=std::min<I>(1023,rows-first);
        ftlpu::VxmCommand cmd;
        auto &cfg=cmd.resident.config;
        cmd.resident.count=n;
        cmd.resident.interval=1;
        cmd.resident.output_each=true;
        cfg.global.compute=cfg.global.lhs=cfg.global.rhs=ftlpu::rtl::Format::Fp32;
        cfg.global.lhs_bits=cfg.global.rhs_bits=1;
        cfg.global.chain=0;
        cfg.active[0]=cfg.active[1]=true;
        cfg.words[0]=static_cast<unsigned>(ftlpu::rtl::VxmOperation::Add);
        const auto [input,latency,ii,frame]=fc::schedule::residentVectorTiming(
            s.target,n,2,true,false,false);
        fc::schedule::emitResidentDomain(s.b,s.loc,cmd,1,frame,s.cursor);
        for (I side=0;side<2;++side) {
          const bool unused=group+1==I(pairs.size()) && side==node.inactiveSumSide;
          for (I operand=0;operand<3;++operand) {
            const bool read=operand!=2;
            if (!read && unused) continue;
            auto home=read?pairs[unused?0:group][operand]:node.out[i];
            home=s.change(home,J{{"hemisphere",(read?side:1-side)?"west":"east"}});
            const I base=field(home,"base_row")+first+(read?0:col*rows);
            for (I byte=0;byte<4;++byte) {
              const I delay=s.target.transport_latency(read?End::Mem:End::VxmResult,
                  read?End::VxmInput:End::Mem,read?Dir::West:Dir::East,slices(home)[byte]).value();
              const I port=read?32+side*16+operand*2:side*8;
              s.mem(s.cursor+input+byte/2+(read?-delay:latency+delay),home,byte,
                    read?"read":"write",base,port+byte%2,{n,1,1},{1,0,0},{ii,1,1});
            }
          }
        }
        s.cursor+=frame;
      }
    }
  }
  s.emit("timeline",J{{"name",node.name},{"start",start},{"end",s.cursor}});
  nodeRanges.push_back(J{{"node",ni},{"name",node.name},{"paired_fp32_sum",true},
                         {"output_dtype",node.outputs[0].dtype},{"add_cycles",total},{"column_pairs",I(pairs.size())},
                         {"nominal_start",start},{"nominal_end",s.cursor}});
}
