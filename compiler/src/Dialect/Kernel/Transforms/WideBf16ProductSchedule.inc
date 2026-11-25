// Capture the activation directly, then fill the unused FIFO input clocks
// from a resident zero word. No copy of the live rows is needed to append it.
void planZeroPaddedFifo(I ni) {
  auto &node=planner.nodes[ni];
  const auto &matrix=node.inputs.front();
  const auto ref=matrix.refs.front(), zero=node.inputs.back().refs.front();
  auto source=cache.at({ref.node,ref.output});
  const bool direct=matrix.shape==planner.nodes[ref.node].outputs[ref.output].shape &&
      text(source,"kind")=="fp16_pair_planar" && field(source,"address_stride")==1 &&
      !field(source,"bank_tile_rows") && !source.get("planar_read") &&
      field(source,"instruction_count")>=matrix.shape[0] &&
      matrix.refs.isWholeProducer(ref,matrix.size());
  if (!direct) {
    const Key scratch{ni,-1};
    last[scratch]=ni;
    source=allocate(scratch,matrix,"both",1);
  }
  node.stagedInputs={!direct};
  node.in={source,cache.at({zero.node,zero.output})};
  node.out={allocate({ni,0},node.outputs.front(),"both",1)};
}

void emitZeroPaddedFifo(I ni) {
  auto &node=planner.nodes[ni];
  const I begin=s.cursor;
  if (node.stagedInputs.front())
    materialize(node.inputs.front(),node.in.front());
  if (!movePlanarFifoTranspose(node.in[0],node.out[0],node.inputs[0].shape,
                               node.outputs[0].shape,{},{},node.in[1]))
    throw std::runtime_error("invalid padded BF16 FIFO placement");
  s.emit("timeline",J{{"name",node.name},{"start",begin},{"end",s.cursor}});
  nodeRanges.push_back(J{{"node",ni},{"name",node.name},{"start",begin},{"end",s.cursor},
                         {"fifo_zero_rows",s.target.memory().bytes_per_word-node.inputs[0].shape[0]}});
}

// One native WS matrix product. A and each vector-loaded weight column
// contain a complete reduction word, including any explicit compiler padding.
void planWideBf16Product(I ni) {
  auto &node=planner.nodes[ni];
  for (const auto &input:node.inputs) {
    const auto first=input.refs.front();
    auto p=cache.at({first.node,first.output});
    const I word=s.target.memory().bytes_per_word;
    if (text(p,"kind")!="fp16_pair_planar" || text(p,"hemisphere")!="both" ||
        field(p,"address_stride")!=1 || p.get("planar_read") ||
        input.shape[1]!=word || field(p,"instruction_count")<input.shape[0] ||
        !input.refs.isWholeProducer(first,planner.nodes[first.node].outputs[first.output].size()))
      throw std::runtime_error("wide BF16 product requires contiguous mirrored planar operands");
    node.in.push_back(s.change(p,J{{"hemisphere","east"}}));
  }
  node.out.push_back(allocate({ni,0},node.outputs[0],"east",1,{},node.in));
}

void emitWideBf16Product(I ni) {
  auto &node=planner.nodes[ni];
  using E=fc::target::StreamEndpoint;
  using D=fc::target::StreamDirection;
  const I rows=node.outputs.front().shape[0], cols=node.outputs.front().shape[1];
  const I blocks=node.in.size()/2, begin=s.cursor, sl=s.target.throughput().tile_rows;
  auto latency=[&](E from,E to,D dir,I slice){return s.target.transport_latency(from,to,dir,slice).value();};
  I nextLoad=begin, previousCompute=begin;
  for (I k=0; k<blocks; ++k) {
    auto a=node.in[2*k], b=node.in[2*k+1];
    I lead=1;
    for (auto id:slices(b)) lead=std::max(lead,1+latency(E::Mem,E::MxmWeight,D::East,id));
    // A shared SRAM queue must finish the preceding activation READ3D first.
    I load=nextLoad+lead;
    if (k && (!planner.mxmBufferOverlap || overlap(node.in[2*k-2],b)))
      load=std::max(load,previousCompute+rows+lead);
    I compute=load+cols;
    if (overlap(a,b)) compute+=lead;
    if (k) compute=std::max(compute,previousCompute+std::max<I>(rows,s.target.throughput().mxm0_accumulator_latency));
    for (I byte=0; byte<2; ++byte) {
      s.mem(load-latency(E::Mem,E::MxmWeight,D::East,slices(b)[byte]),b,byte,"read",
            field(b,"base_row"),16+byte,{cols,1,1},{1,0,0});
      s.mem(compute-latency(E::Mem,E::MxmActivation,D::East,slices(a)[byte]),a,byte,"read",
            field(a,"base_row"),4+byte,{rows,1,1},{1,0,0});
    }
    auto issue=[&](bool iw) {
      const bool last=k+1==blocks;
      J op{{"cycle",iw?load:compute},{"unit_id",0},{"opcode",iw?"iw":"compute"},
           {"weight_buffer",planner.mxmBufferOverlap?k%2:0},{"weight_column",0},{"activation_stream_base",4},{"output_stream_base",24},
           {"repeat_count",iw?cols:rows},{"repeat_interval",1},{"accumulator_address",0},{"accumulator_row_stride",1},
           {"accumulator_destination",iw || last?"stream":"sram"},{"accumulator_clear",iw || last},
           {"data_format","bf16"},{"weight_load_mode",iw?"vector":"block"},{"weight_inner_column",0},
           {"weight_input_mode","direct16"},{"weight_stream_base",iw?16:0},{"repeat_weight_column_stride",iw?1:0}};
      if (!iw && last) op["accumulator_output_format"]=node.outputs[0].dtype=="f32"?"fp32":"bf16";
      s.emit("mxm_issue",std::move(op));
    };
    issue(true); issue(false);
    previousCompute=compute;
    nextLoad=compute;
  }
  auto dest=node.out.front();
  for (I byte=0; byte<I(slices(dest).size()); ++byte) {
    const I at=previousCompute+s.target.mxm_first_result_latency()+
        latency(E::MxmResult,E::Mem,D::West,slices(dest)[byte]);
    s.mem(at,dest,byte,"write",field(dest,"base_row"),s.target.streams().streams_per_direction+24+byte,
          {rows,1,1},{1,0,0});
    s.cursor=std::max(s.cursor,at+rows+sl);
  }
  s.emit("timeline",J{{"name",node.name},{"start",begin},{"end",s.cursor}});
  s.emit("timeline",J{{"name","imem.drain."+node.name},{"start",s.cursor-1},{"end",s.cursor}});
  nodeRanges.push_back(J{{"node",ni},{"name",node.name},{"start",begin},{"end",s.cursor},{"bf16_reduction_words",blocks}});
}
