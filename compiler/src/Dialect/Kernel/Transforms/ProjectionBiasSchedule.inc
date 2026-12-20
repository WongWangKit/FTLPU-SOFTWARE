// Native accumulator words are striped by output feature across hemispheres.
// Read their four byte planes at the VXM fixed FP32 ports. Each input bias
// word is reused for every token; only the sum is rounded to BF16.
struct ProjectionWordRun {
  I row, count, side, address;
  mlir::DictionaryAttr home;
};
std::map<I, std::vector<std::vector<ProjectionWordRun>>> projectionBiasSources;

bool canWriteStripedProjection(Node &node, I oi) {
  if (tightFitMemory || node.projectionSolvePeer>=0 || node.projectionConvGroup>=0 ||
      node.projectionVectorMember || !node.module ||
      s.target.memory().banks_per_slice!=2 || s.target.memory().hemispheres!=2 ||
      s.target.throughput().mxms_per_hemisphere!=2 || s.target.streams().streams_per_direction<8 ||
      text(node.out[oi],"kind")!="fp32_hemisphere_pair_planar")
    return false;
  auto op=llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(node.outputSlots[oi].op);
  if (!op || op.getKind()!="linear" || !op.getConfig().get("rhs_block_scales") ||
      !llvm::cast<mlir::RankedTensorType>(op.getWeight().getType()).getElementType().isInteger(8))
    return false;
  const I tile=s.target.throughput().mxm_rows;
  const auto config=op.getConfig();
  if (node.opensActivationWindow) {
    auto sum=config.getAs<mlir::BoolAttr>("paired_sum_overlap");
    if (!sum || !sum.getValue() || s.target.streams().streams_per_direction<24) return false;
  }
  return field(config,"m")>1 && field(config,"m")<=tile &&
         field(config,"graph_live_output_columns",field(config,"n"))>2*tile;
}

bool canStripeProjectionResult(Node &node, I oi, llvm::ArrayRef<I> consumers) {
  if (!canWriteStripedProjection(node,oi) || consumers.empty() ||
      !llvm::all_of(consumers,[&](I user){return planner.nodes[user].projectionBias;})) return false;
  auto op=llvm::cast<fc::tensor::ProjectionTaskOp>(node.outputSlots[oi].op);
  return field(op.getConfig(),"k")==s.target.throughput().mxm_rows;
}

void planProjectionBias(I ni) {
  auto &node = planner.nodes[ni];
  const auto &x = node.inputs[0];
  const I rows = x.shape[0], cols = x.shape[1],
          word = s.target.memory().bytes_per_word;
  const auto br = node.inputs[1].refs.front();
  auto bias = cache.at({br.node, br.output});
  if (text(bias, "hemisphere") != "both" || slices(bias).size() != 4)
    throw std::runtime_error(
        "projection bias requires a mirrored four-plane coefficient");
  node.in = {bias};
  auto &blocks = projectionBiasSources[ni];
  blocks.resize(node.outputs.size());
  std::vector<mlir::DictionaryAttr> occupied{bias};
  for (I block = 0; block < I(blocks.size()); ++block) {
    auto &runs = blocks[block];
    for (I row = 0; row < rows; ++row) {
      const I index = row * cols + block * word;
      const auto ref = x.refs.at(index);
      const auto home = cache.at({ref.node, ref.output});
      const auto &shape = planner.nodes[ref.node].outputs.at(ref.output).shape;
      if (shape.size() != 2 || shape[1] % (2 * word) || ref.index % word ||
          text(home, "kind") != "fp32_hemisphere_pair_planar" ||
          slices(home).size() != 4)
        throw std::runtime_error(
            "projection bias requires native FP32 accumulator words");
      const I column = ref.index % shape[1], side = column / word % 2;
      const I address =
          field(home, "base_row") +
          (column / (2 * word) * shape[0] + ref.index / shape[1]) *
              field(home, "address_stride");
      for (I lane = 0; lane < std::min(word, cols - block * word); ++lane) {
        const auto r = x.refs[index + lane];
        if (r.node != ref.node || r.output != ref.output ||
            r.index != ref.index + lane)
          throw std::runtime_error(
              "noncontiguous projection bias source lanes");
      }
      const I stripe=field(home,"bank_tile_rows");
      const I bank=field(home,"bank")^(stripe ? ((address-field(home,"base_row"))/stripe)%2 : 0);
      auto local = s.change(home, J{{"hemisphere", side ? "west" : "east"},
                                    {"bank",bank}});
      // The shared VXM control consumes both physical halves together.
      // Its result on the opposite side cannot use the other input ICU.
      if (!llvm::is_contained(occupied, home))
        occupied.push_back(home);
      if (!runs.empty() && runs.back().home == local &&
          address == runs.back().address + runs.back().count)
        ++runs.back().count;
      else
        runs.push_back({row, 1, side, address, local});
      if (side != runs.front().side)
        throw std::runtime_error(
            "projection output word changes hemisphere between token rows");
    }
  }
  const bool native=bool(planner.policies.get("ftlpu.vxm_rne_boundaries"));
  if (native) {
    Tensor temp;
    temp.shape={std::min<I>({rows,1023,s.target.memory().words_per_bank}),word};
    temp.dtype="f32";
    const Key scratch{ni,-1};
    last[scratch]=ni;
    auto home=allocate(scratch,temp,"both",1,{},occupied);
    node.workspaces.push_back(home);
    occupied.push_back(home);
  }
  for (I block = 0; block < I(blocks.size()); ++block) {
    const I source = blocks[block].front().side;
    const I destination = native ? source : 1-source;
    // Each output word can have different simultaneous readers. Honor
    // their recorded queue constraints without reserving sibling words.
    const Key key{ni, block};
    node.out.push_back(allocate(key, node.outputs[block],
                                destination ? "west" : "east", 1, {},
                                sharedReadExclusions(key, occupied)));
  }
}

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
  const I begin = s.cursor, streams = s.target.streams().streams_per_direction;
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
      const auto &run = blocks[block][segment];
      if (planner.policies.get("ftlpu.vxm_rne_boundaries")) {
        emitResidentProjectionBias(ni,block,segment,paired);
        continue;
      }
      I lead = 0;
      for (auto p : {run.home, node.in[0],
                     paired ? blocks[block + 1][segment].home : run.home})
        for (I slice : slices(p))
          lead = std::max(lead, slice / s.group);
      const I issue = s.cursor + lead + 1;
      for (I side = 0; side < 2; ++side) {
        const I other = paired && side != run.side;
        const auto &part = blocks[block + other][segment];
        const auto home =
            s.change(part.home, J{{"hemisphere", side ? "west" : "east"}});
        const auto bias =
            s.change(node.in[0], J{{"hemisphere", side ? "west" : "east"}});
        const I srcBase = streams + side * 16;
        for (I byte = 0; byte < 4; ++byte) {
          s.mem(issue - slices(home)[byte] / s.group, home, byte, "read",
                part.address, srcBase + byte, {run.count, 1, 1}, {1, 0, 0});
          s.mem(issue - slices(bias)[byte] / s.group, bias, byte, "read",
                field(bias, "base_row") + node.biasWordOffset + block + other, srcBase + 4 + byte,
                {run.count, 1, 1}, {0, 0, 0});
        }
        if (!paired && side != run.side)
          continue;
        auto dest = node.out[block + other];
        for (I byte = 0; byte < 2; ++byte) {
          const I write = issue + 9 + slices(dest)[byte] / s.group;
          s.mem(write, dest, byte, "write", field(dest, "base_row") + run.row,
                side * 8 + 6 + byte, {run.count, 1, 1}, {1, 0, 0});
          s.cursor = std::max(s.cursor, write + run.count +
                                            s.target.throughput().tile_rows);
        }
      }
      for (I col = 0; col < 8; ++col)
        s.vxm(issue, col, col ? "bypass" : "add",
              col ? "previous" : "stream_f32", 0,
              col ? "immediate" : "stream_f32", col ? 0 : 4, "local", "local",
              "west", col == 7 ? "bf16" : "fp32", col == 7 ? 6 : -1, run.count);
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
