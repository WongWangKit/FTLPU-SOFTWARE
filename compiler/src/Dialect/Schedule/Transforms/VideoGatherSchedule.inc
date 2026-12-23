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
