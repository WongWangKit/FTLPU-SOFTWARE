// Direct partitioned FP32 row scaling and addition.
mlir::LogicalResult emitNativePackedUpdate(mlir::IRRewriter &r,
    mlir::func::FuncOp function,const target::LPUTargetModel &target) {
  auto words=function->getAttrOfType<mlir::ArrayAttr>("native_packed_update_lhs");
  auto rhs=function->getAttrOfType<mlir::ArrayAttr>("native_packed_update_rhs");
  auto ops=function.getOps<kernel::VectorAluOp>();
  auto op=*ops.begin();
  const auto type=op.getResult().getType();
  const bool fp32Result=type.getElementType().isF32();
  const int64_t bytes=fp32Result?4:2;
  const auto scratchHomes=function->getAttrOfType<mlir::ArrayAttr>("native_scale_scratch");
  const auto coeffHomes=function->getAttrOfType<mlir::ArrayAttr>("native_scale_coefficients");
  const auto outputs=function->getAttrOfType<mlir::ArrayAttr>("native_scale_outputs");
  const int64_t chains=scratchHomes?int64_t(scratchHomes.size()):1;
  const int64_t height=type.getDimSize(0)/2;
  if(chains>4 || chains<1 || height%chains || type.getDimSize(1)%(32*chains) ||
      (chains>1 && (!outputs || outputs.size()!=chains || !coeffHomes || coeffHomes.size()!=chains)))
    return function.emitError("invalid packed update chain layout");
  const int64_t count=type.getNumElements()/64/chains;
  const auto homeAt=[](mlir::ArrayAttr homes,int64_t i){return llvm::cast<mlir::DictionaryAttr>(homes[i]);};
  auto out=op->getAttrOfType<mlir::DictionaryAttr>("ftlpu.vector_result_placement");
  const auto field=[](mlir::DictionaryAttr d,llvm::StringRef key) {
    return d.getAs<mlir::IntegerAttr>(key).getInt();
  };
  const auto sideOf=[](mlir::DictionaryAttr p) {
    return p.getAs<mlir::StringAttr>("hemisphere").getValue()=="west"?1:0;
  };
  if(!rhs || words.size()!=2*count*chains || rhs.size()!=words.size())
    return function.emitError("invalid native packed update word plan");
  llvm::SmallVector<mlir::DictionaryAttr> sources[2][2];
  for(int64_t i=0;i<2*count*chains;++i) {
    auto a=llvm::cast<mlir::DictionaryAttr>(words[i]), b=llvm::cast<mlir::DictionaryAttr>(rhs[i]);
    const auto side=sideOf(a.getAs<mlir::DictionaryAttr>("placement"));
    if(side!=sideOf(b.getAs<mlir::DictionaryAttr>("placement")))
      return function.emitError("packed operands must share source hemisphere");
    sources[0][side].push_back(a);sources[1][side].push_back(b);
  }
  r.setInsertionPoint(op);
  auto module=function->getParentOfType<mlir::ModuleOp>();
  auto mode=module->getAttrOfType<mlir::BoolAttr>("ftlpu.vxm_output_each");
  const bool stream=mode && mode.getValue();
  const bool scale=op.getKind()=="multiply";
  const int64_t latency=stream?5+int64_t(scale):8+int64_t(scale);
  const int64_t ii=stream?latency+1:1;
  auto scratch=function->getAttrOfType<mlir::DictionaryAttr>("native_packed_rne_scratch");
  if (bool(scratch)!=(stream && !fp32Result && module->hasAttr("ftlpu.vxm_rne_boundaries")))
    return function.emitError("resident packed RNE workspace disagrees with plan");
  const int64_t start=stream?target.streams().system_register_columns+target.throughput().tile_rows+2:96;
  if(stream) {
    auto rne=module->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_bf16_rne_spill");
    if(count<1 || count>1023 || (!scale && op.getKind()!="add") ||
       (!fp32Result && (!rne || rne.getValue())) ||
       !op.getLhs().getType().getElementType().isF32() ||
       !op.getRhs().getType().getElementType().isF32())
      return op.emitError("invalid native FP32 packed stream domain or spill policy");
    VxmCommand command;
    auto &cfg=command.resident.config;
    cfg.global.lhs=cfg.global.rhs=cfg.global.compute=rtl::Format::Fp32;
    cfg.global.lhs_bits=cfg.global.rhs_bits=1;
    for(int c=0;c<chains;++c) {
      cfg.active[2*c]=cfg.active[2*c+1]=true;
      cfg.words[2*c]=scale?3:1;
    }
    command.resident.count=count;
    command.resident.output_each=true;
    emitResidentDomain(r,op.getLoc(),command,1,start+count*ii+target.throughput().tile_rows+1);
  }
  for(int operand=0;operand<2;++operand)for(int side=0;side<2;++side) {
    if(sources[operand][side].size()!=count*chains) return function.emitError("packed update partitions must be balanced");
    for(int c=0;c<chains;++c) {
    auto input=llvm::ArrayRef<mlir::DictionaryAttr>(sources[operand][side]).slice(c*count,count);
    // Each retained producer contributes a closed affine MEM read run. Runs
    // join at the VXM input, without a temporary matrix or inactive ALUs.
    for(int64_t first=0;first<count;) {
      const auto home=input[first].getAs<mlir::DictionaryAttr>("placement");
      const auto address=field(input[first],"address");
      int64_t n=1,stride=0;
      if(first+1<count && input[first+1].getAs<mlir::DictionaryAttr>("placement")==home)
        stride=field(input[first+1],"address")-address;
      while(first+n<count && input[first+n].getAs<mlir::DictionaryAttr>("placement")==home &&
          field(input[first+n],"address")==address+n*stride) ++n;
      const auto port=operand && coeffHomes?homeAt(coeffHomes,c):home;
      auto ids=port.getAs<mlir::ArrayAttr>("slices");
      for(int byte=0;byte<4;++byte) {
        const int64_t slice=llvm::cast<mlir::IntegerAttr>(ids[byte]).getInt();
        const auto route=*target.transport_latency(target::StreamEndpoint::Mem,
            target::StreamEndpoint::VxmInput,target::StreamDirection::West,slice);
        const auto skew=stream?byte/2:0;
        direct_domain_detail::emitMemDomain(r,op.getLoc(),target,start+first*ii+skew-route,
            side*target.memory().slices_per_hemisphere+slice,"read",address-field(home,"base_row")+field(port,"base_row"),
            32+side*16+4*c+(stream?operand*2+byte%2:operand*4+byte),n,ii,stride,1,1,0,1,1,0,-1,field(port,"bank"));
      }
      first+=n;
    }
    }
  }
  mlir::Value current=op.getLhs();
  if(!stream) for(int col=0;col<8;++col) {
    auto v=ffn_detail::create_vxm(r,op.getLoc(),current,current,type,start-1,col,
        col?llvm::StringRef("bypass"):op.getKind(),col?"previous":"stream_f32",0,0.f,
        col?"immediate":"stream_f32",col?0:4,0.f,col==7 && !fp32Result?"bf16":"fp32",col==7?6:-1,
        count,1,"east","west",-1,false,false,true,false,8);
    if(!col) {
      v->setAttr("lhs_stream_source",r.getStringAttr("local"));
      v->setAttr("rhs_stream_source",r.getStringAttr("local"));
    }
    current=v.getResult();
  }
  auto ids=out.getAs<mlir::ArrayAttr>("slices");
  if(!ids || int64_t(ids.size())!=bytes)
    return function.emitError("packed update result must have one slice per result byte");
  int64_t end=start+latency+count;
  int64_t resultAt=start+latency, resultII=ii;
  if(scratch) {
    // Keep the product FP32. The next command converts it at the BF16
    // ingress and returns each row to its original hemisphere.
    auto tmp=scratch.getAs<mlir::ArrayAttr>("slices");
    if(!tmp || tmp.size()!=4 || field(scratch,"instruction_count")<count)
      return function.emitError("invalid FP32 packed conversion workspace");
    const int64_t next=start+count*ii+target.throughput().tile_rows+1;
    VxmCommand cast;
    auto &cfg=cast.resident.config;
    cfg.global.lhs=rtl::Format::Fp32;
    cfg.global.lhs_bits=1;
    cfg.global.compute=cfg.global.rhs=rtl::Format::Bf16;
    for(int c=0;c<chains;++c) {
      cfg.active[2*c]=cfg.active[2*c+1]=true;
      cfg.words[2*c]=32;
      cast.immediate[2*c]=0u;
    }
    cast.resident.count=count;
    cast.resident.output_each=true;
    resultII=6;
    resultAt=next+start+5;
    emitResidentDomain(r,op.getLoc(),cast,1,start+count*resultII+target.throughput().tile_rows+1,next);
    for(int c=0;c<chains;++c)for(int side=0;side<2;++side)for(int b=0;b<4;++b) {
      auto buf=scratchHomes?homeAt(scratchHomes,c):scratch;
      const auto slice=llvm::cast<mlir::IntegerAttr>(buf.getAs<mlir::ArrayAttr>("slices")[b]).getInt();
      const auto physical=side*target.memory().slices_per_hemisphere+slice;
      const auto wr=*target.transport_latency(target::StreamEndpoint::VxmResult,
          target::StreamEndpoint::Mem,target::StreamDirection::East,slice);
      const auto rd=*target.transport_latency(target::StreamEndpoint::Mem,
          target::StreamEndpoint::VxmInput,target::StreamDirection::West,slice);
      direct_domain_detail::emitMemDomain(r,op.getLoc(),target,start+latency+wr+b/2,
          physical,"write",field(buf,"base_row"),(1-side)*8+2*c+b%2,count,ii,1,1,1,0,1,1,0,-1,field(buf,"bank"));
      // At each phase every scratch queue feeds exactly one conversion
      // chain. Rotate which row stripe it supplies without a MEM copy.
      const int64_t stripe=height/chains, phaseWords=count/chains;
      for(int phase=0;phase<chains;++phase) {
        const int dst=(c+phase)%chains;
        direct_domain_detail::emitMemDomain(r,op.getLoc(),target,next+start-rd+b/2+phase*phaseWords*resultII,
            physical,"read",field(buf,"base_row")+dst*stripe,32+side*16+4*dst+b%2,
            stripe,resultII,1,count/height,stripe*resultII,height,1,1,0,-1,field(buf,"bank"));
      }
    }
  }
  for(int c=0;c<chains;++c)for(int side=0;side<2;++side)for(int byte=0;byte<bytes;++byte) {
    auto dest=outputs?homeAt(outputs,c):out;
    const int64_t slice=llvm::cast<mlir::IntegerAttr>(dest.getAs<mlir::ArrayAttr>("slices")[byte]).getInt();
    const auto route=*target.transport_latency(target::StreamEndpoint::VxmResult,
        target::StreamEndpoint::Mem,target::StreamDirection::East,slice);
    const int64_t at=resultAt+route+(stream?(fp32Result?byte/2:!scratch):-1);
    const int64_t phaseWords=count/chains;
    for(int phase=0;phase<chains;++phase)
      direct_domain_detail::emitMemDomain(r,op.getLoc(),target,at+phase*phaseWords*resultII,
          side*target.memory().slices_per_hemisphere+slice,"write",
          field(dest,"base_row")+((c+chains-phase)%chains)*phaseWords,
          (1-side)*8+2*c+(stream?byte%2:6+byte),phaseWords,resultII,1,1,1,0,1,1,0,-1,field(dest,"bank"));
    end=std::max(end,at+(count-1)*resultII+4);
  }
  mlir::OperationState timeline(op.getLoc(),TimelineOp::getOperationName());
  timeline.addAttributes({r.getNamedAttr("name",r.getStringAttr(scale?"vector.native_row_scale":"vector.native_partitioned_add")),
      r.getNamedAttr("start",r.getI64IntegerAttr(start-1)),r.getNamedAttr("end",r.getI64IntegerAttr(end))});
  r.create(timeline);
  mlir::OperationState binding(op.getLoc(),BindingOp::getOperationName());
  binding.addTypes(type);
  binding.addAttributes({r.getNamedAttr("index",r.getI64IntegerAttr(0)),
      r.getNamedAttr("access",r.getStringAttr("output")),r.getNamedAttr("role",r.getStringAttr("result")),
      r.getNamedAttr("bytes",r.getI64IntegerAttr(type.getNumElements()*bytes)),r.getNamedAttr("placement",out)});
  r.replaceOp(op,llvm::cast<BindingOp>(r.create(binding)).getValue());
  return mlir::success();
}
