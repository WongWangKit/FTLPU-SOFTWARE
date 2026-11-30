// Shared by the input, the hardware address map and the history export.
// Each spatial band holds all incoming frames at fixed addresses. A one-line
// halo allows a Gather to select any of its 20 row indices on one MEM bank.
struct VideoSlab { mlir::DictionaryAttr home; I firstY,rows,rowWords; };
std::map<Key,VideoSlab> videoSlabs;
std::map<I,mlir::DictionaryAttr> videoMaps;
void videoBinding(Tensor value,mlir::DictionaryAttr home,const std::string &name) {
  const I index=inputs.size();
  s.function.insertArgument(s.function.getNumArguments(),type(&s.context,value),mlir::DictionaryAttr{},s.loc);
  s.binding(value,home,"input",index,name,s.function.getArgument(s.function.getNumArguments()-1));
  inputs.push_back(std::move(value));
}
mlir::DictionaryAttr videoScanline(const CausalGatherView &f,const VideoSlab &slab,I y) {
  const I word=s.target.memory().bytes_per_word, lanes=s.target.throughput().lanes_per_tile;
  const I rotate=(((9*f.time+3*y)*f.c)%word+word)%word;
  if(rotate%lanes)throw std::logic_error("partial superlane in Gather input");
  return s.change(slab.home,J{{"kind","fp16_rotated_word_planar"},{"word_lane_rotation",rotate},
      {"base_row",field(slab.home,"base_row")+(f.time*slab.rows+y-slab.firstY)*slab.rowWords},
      {"instruction_count",slab.rowWords},{"storage_shape",s.array({1,f.w*f.c})}});
}
void bindVideoGather(I ni) {
  auto &n=planner.nodes[ni];const auto &v=*n.videoGather;
  const I word=s.target.memory().bytes_per_word,lanes=s.target.throughput().lanes_per_tile;
  if(v.band<0) {
    for(I band=0;band<v.h;band+=v.bandRows) {
      const Key id{v.chain,band};
      if(!videoSlabs.count(id)) {
        const I begin=std::max<I>(0,band-1),end=std::min(v.h,band+v.bandRows+1),rw=v.w*v.c/word;
        const I size=planner.gatherFrameBudget*(end-begin)*rw+1;
        Tensor shape;shape.dtype="bf16";shape.shape={size,word};
        const Key key{-17,I(videoSlabs.size())};last[key]=planner.nodes.size();
        const auto home=allocate(key,shape,"east",1);
        videoSlabs.emplace(id,VideoSlab{home,begin,end-begin,rw});
        Tensor zero;zero.shape={1,word};zero.dtype="bf16";zero.constant=planner.deltaConstantId++;
        zero.data.resize(word*2);
        videoBinding(std::move(zero),s.change(home,J{{"base_row",field(home,"base_row")+size-1},
            {"instruction_count",1}}),n.name+".pad"+std::to_string(band));
      }
      const auto &slab=videoSlabs.at(id);
      auto logical=n.inputs.front();logical.shape={v.h,v.w*v.c};
      for(I y=slab.firstY;y<slab.firstY+slab.rows;++y)
        videoBinding(sliceRows(logical,y,1),videoScanline(v,slab,y),
                     n.name+".band"+std::to_string(band)+".y"+std::to_string(y));
    }
    cache[{ni,0}]=videoSlabs.at({v.chain,0}).home;
    return;
  }
  const auto &slab=videoSlabs.at({v.chain,v.band});
  const I groups=v.c/lanes,sl=word/lanes,m=v.pixels.size(),blocks=(27*v.c+word-1)/word;
  const I base=field(slab.home,"base_row"),zero=base+field(slab.home,"instruction_count")-1;
  Tensor map;map.shape={blocks*m,word};map.dtype="bf16";map.constant=planner.deltaConstantId++;
  map.data.resize(map.size()*2);
  for(I block=0;block<blocks;++block)for(I row=0;row<m;++row) {
    const I p=v.pixels[row],y=p/v.w,x=p%v.w;
    const I shift=(groups*(9*v.time+3*(y-1)+x-1)%sl+sl)%sl;
    for(I k=0;k<sl;++k) {
      const I seg=block*sl+k,tap=seg/groups,dt=tap/9,dy=tap/3%3,dx=tap%3;
      const I sy=y+dy-1,sx=x+dx-1,tile=(shift+k)%sl;
      I address=zero;
      if(tap<27 && sy>=0 && sy<v.h && sx>=0 && sx<v.w) {
        if(sy<slab.firstY || sy>=slab.firstY+slab.rows)throw std::logic_error("Gather outside spatial halo");
        address=base+((v.time+dt)*slab.rows+sy-slab.firstY)*slab.rowWords+
                (sx*groups+seg%groups)/sl;
      }
      if(address<0 || address>65535)throw std::runtime_error("MEM Gather map exceeds 16-bit address field");
      const I at=((block*m+row)*word+tile*lanes)*2;
      map.data[at]=map.data[at+1]=address&255;
      map.data[at+2]=map.data[at+3]=address>>8;
    }
  }
  const Key key{-18,ni};last[key]=ni;
  std::vector<mlir::DictionaryAttr> avoid;
  V used;
  for(I plane:slices(slab.home))for(I i=plane/s.group*s.group;i<(plane/s.group+1)*s.group;++i)
    if(!llvm::is_contained(used,i))used.push_back(i);
  for(I bank=0;bank<2;++bank)avoid.push_back(s.placement("fp16_pair_planar",used,"east",bank,0,1));
  const auto side=(ni%2)?"east":"west";
  mlir::DictionaryAttr place;
  try {place=allocate(key,map,side,1,{},avoid);}
  catch(const GraphSramAllocationFailure&) {place=allocate(key,map,ni%2?"west":"east",1,{},avoid);}
  videoMaps[ni]=place;videoBinding(std::move(map),place,n.name+".map");
}
void planVideoGather(I ni) {
  auto &n=planner.nodes[ni];const auto &v=*n.videoGather;
  if(v.band<0)return;
  // Place the mirrored destination on the inward route of the Gather.
  // West consumes the passing stream; East captures it with a WriteTap.
  const auto src=videoSlabs.at({v.chain,v.band}).home;
  const I rows=field(videoMaps.at(ni),"instruction_count");
  auto preferred=s.placement("fp16_pair_planar",{0,1},"both",1,0,rows);
  auto home=allocate({ni,0},n.outputs[0],"both",1,preferred,{videoMaps.at(ni),src});
  n.out.push_back(home);
}
void emitVideoGather(I ni) {
  auto &n=planner.nodes[ni];const auto &v=*n.videoGather;
  if(v.band<0)return;
  const auto map=videoMaps.at(ni),src=videoSlabs.at({v.chain,v.band}).home,dst=n.out.front();
  const I width=s.target.streams().streams_per_direction,rows=field(map,"instruction_count");
  const auto m=slices(map),a=slices(src),d=slices(dst);
  const I begin=s.cursor,beat=begin+2*s.target.streams().system_register_columns+2;
  const bool cross=text(map,"hemisphere")=="west";
  const bool tap=d[0]/s.group<a[0]/s.group && d[1]/s.group<a[1]/s.group;
  auto remote=s.change(dst,J{{"hemisphere","west"}}),local=s.change(dst,J{{"hemisphere","east"}});
  for(I b=0;b<2;++b) {
    const I mg=m[b]/s.group,ag=a[b]/s.group,dg=d[b]/s.group;
    if(!cross && mg==ag)throw std::runtime_error("Gather map would read its source SR column");
    const I travel=cross?mg+ag+2:std::abs(mg-ag);
    const I read=(cross || mg>ag?width:0)+8+b,mapStream=(!cross && mg>ag?width:0)+8+b;
    s.mem(beat-travel,map,b,"read",field(map,"base_row"),read,{rows,1,1},{1,0,0});
    s.emit("mem_transfer",J{{"cycle",beat},{"hemisphere",0},{"slice",a[b]},{"bank",field(src,"bank")},
       {"opcode","gather"},{"address",0},{"packed_stream",width+12+b},{"map_stream",mapStream},
       {"repeat_count",rows},{"repeat_interval",1},{"address_stride",0}});
    if(tap)s.mem(beat+ag-dg,local,b,"write_tap",field(dst,"base_row"),width+12+b,{rows,1,1},{1,0,0});
    s.mem(beat+ag+dg+2,remote,b,"write",field(dst,"base_row"),12+b,{rows,1,1},{1,0,0});
    s.cursor=std::max(s.cursor,beat+ag+dg+2+rows+s.target.throughput().tile_rows);
  }
  if(!tap) {auto addresses=range(rows);s.copy(remote,local,addresses,addresses);}
  nodeRanges.push_back(J{{"node",ni},{"name",n.name},{"gather_words",rows},{"local_tap",tap}});
  s.emit("timeline",J{{"start",begin},{"end",s.cursor},{"name",n.name}});
}
mlir::DictionaryAttr videoHistoryHome(const Tensor &value) {
  if(value.refs.empty())return {};
  const auto first=value.refs.front();
  if(first.node<0 || !planner.nodes[first.node].videoGather || planner.nodes[first.node].videoGather->band>=0)return {};
  llvm::SmallVector<mlir::Attribute> pieces;
  for(I at=0;at<value.size();) {
    const auto r=value.refs[at];
    const auto &meta=planner.nodes[r.node].videoGather;
    if(!meta || meta->band>=0 || r.index || r.output) return {};
    const I count=meta->h*meta->w*meta->c;
    if(at+count>value.size())return {};
    for(I i=0;i<count;++i) {
      const auto other=value.refs[at+i];
      if(other.node!=r.node || other.output!=r.output || other.index!=i)return {};
    }
    for(I y=0;y<meta->h;++y)pieces.push_back(videoScanline(*meta,
        videoSlabs.at({meta->chain,y/meta->bandRows*meta->bandRows}),y));
    at+=count;
  }
  auto firstPiece=llvm::cast<mlir::DictionaryAttr>(pieces.front());
  mlir::NamedAttrList attrs(firstPiece);attrs.erase("storage_shape");attrs.set("output_pieces",s.b.getArrayAttr(pieces));
  return attrs.getDictionary(&s.context);
}
