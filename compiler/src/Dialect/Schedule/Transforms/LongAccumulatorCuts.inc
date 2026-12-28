// Across independent ACC chains the next WS group normally restarts on
// weight buffer zero. Keep the buffers alternating instead, including the
// transitions where a sibling takes a different projection. A PAGE_HOLD
// stops the old activation and return at their actual in-flight positions.
// Neither the MXM accumulator rows nor any data/scale routes are changed.
void compactLongAccumulatorCuts() {
#if defined(FTLPU_EXPERIMENTAL_PAGE_HOLD) && defined(FTLPU_EXPERIMENTAL_VXM_COLUMNS)
  using WS=fc::target::NativeProjectionTiming;
  using Op=mlir::Operation*;
  using Tile=fc::schedule::NativeW8TileOp;
  using Mem=fc::schedule::MemTransferOp;
  using Line=fc::schedule::TimelineOp;
  using Port=std::tuple<I,I,I>;
  if(!planner.pipelinedColumns || !planner.independentHalfScales ||
     !planner.directColumnRows || !planner.columnPipeline || !planner.splitMxmResults ||
     !weightPingPong || !graphScheduleEnabled || !graphScheduleBoundary.empty() ||
     terminalSumPackets.empty() || s.target.streams().streams_per_direction!=32)return;
  const I rows=planner.columnRows(), width=s.target.throughput().mxm_rows;
  const I lead=WS::computeOffset(width);
  if(!WS::supportsLongSweep(s.target,rows) || rows<=lead+1 ||
     ftlpu::rtl::Config::accumulator_banks!=2 || !(ftlpu::rtl::Config::read_to_write%2))return;
  const I drain=physicalStreamFlight()+3*(s.target.throughput().tile_rows-1);
  const I result=WS::resultOffset()+WS::writeOffset(0);
  const bool trace=std::getenv("FTLPU_GRAPH_PROGRESS")!=nullptr;
  auto at=[](Op p){return integer(p,"cycle");};
  auto mode=[](Op p){return p->getAttrOfType<mlir::StringAttr>("backend").getValue();};
  struct Access {
    I tick,end,side,slice,bank,sr,n,ii;
    Op op;
    bool read,delayed;
    Port port()const{return {side,slice,bank};}
  };
  std::map<I,std::map<I,Op>> waves;
  std::map<I,I> shifts;
  std::vector<Access> mem;
  std::vector<std::pair<I,I>> vectors;
  for(auto &op:s.function.front()) {
    if(auto line=llvm::dyn_cast<Line>(op)) {
      if(line.getName().contains("drain."))return;
      if(!line.getName().starts_with("c2c.window.binding:"))continue;
      const I end=integer(&op,"end");
      if(end-integer(&op,"start")!=1 || !shifts.emplace(end,0).second)return;
    } else if(llvm::isa<Tile>(op)) {
      const I unit=integer(&op,"unit_id"),offset=integer(&op,"compute_offset");
      if(unit<0 || unit>=4 || op.hasAttr("second_scale_at") || op.hasAttr("weight_format") ||
         integer(&op,"tokens")!=rows || integer(&op,"load_offset")!=WS::loadOffset ||
         offset<lead || offset>lead+1 || !waves[at(&op)+offset].emplace(unit,&op).second)return;
    } else if(auto m=llvm::dyn_cast<Mem>(op)) {
      const I n=m.getRepeatCount(),ii=m.getRepeatInterval();
      if(n<=0 || ii<=0 || integer(&op,"group_count")!=1 || integer(&op,"wave_count")!=1 ||
         op.hasAttr("weight_ready_cycle") ||
         (m.getOpcode()!="read" && m.getOpcode()!="write" && m.getOpcode()!="write_tap"))return;
      const auto delay=op.getAttrOfType<mlir::BoolAttr>("delay3");
      mem.push_back({at(&op),at(&op)+(n-1)*ii+1,I(m.getHemisphere()),I(m.getSlice()),
                     integer(&op,"bank"),I(m.getPackedStream()),n,ii,&op,
                     m.getOpcode()=="read",delay && delay.getValue()});
    } else if(llvm::isa<fc::schedule::NativeVxmFramesOp>(op)) {
      if(!op.hasAttr("ftlpu.column_program") || integer(&op,"frames")!=1)return;
      vectors.emplace_back(at(&op),at(&op)+integer(&op,"frame_interval"));
    } else if(!llvm::isa<fc::schedule::BindingOp>(op))return;
  }
  if(shifts.size()<2 || waves.empty())return;
  llvm::sort(mem,[](const auto &a,const auto &b){return a.tick<b.tick;});
  auto advanceAt=[&](I stop,auto next)->I {
    if(next==waves.begin() || next==waves.end())return 0;
    const auto before=std::prev(next);
    const I prior=before->first,head=next->first,advance=head-prior-rows;
    const I cut=stop-advance,through=head+result+drain;
    if(advance<=0 || cut<=prior+drain || head-stop>WS::launch+lead+1 ||
       head-stop<lead)return 0;
    auto reject=[&](int line)->I {
      if(trace)llvm::errs()<<"ACC cut rejected at "<<stop<<" line "<<line<<"\n";
      return 0;
    };
    // One complete load and its compute must be on the same side of the
    // stop. A live accumulator of a folded panel can span the boundary.
    bool retired=false;
    std::set<std::pair<I,I>> oldX,newX;
    for(auto v:{before,next})for(auto [unit,q]:v->second) {
      const bool old=v==before;
      const I port=integer(q,"activation_stream");
      if((old?at(q)>=stop:at(q)<stop) || (port!=30 && port!=22) ||
         integer(q,"result_stream")!=44-4*(unit%2) ||
         integer(q,"weight_stream")!=24+2*(unit%2))return reject(__LINE__);
      retired|=old && mode(q)=="acc_out";
      for(I b=0;b<2;++b)(old?oldX:newX).emplace(unit/2,port+b);
    }
    if(!retired)return 0;
    // Before the new load, only the last MXM activation and its private
    // result streams may still be busy. Do not borrow from a VXM train.
    for(auto [start,end]:vectors)
      if(start<through && end+drain>cut)return reject(__LINE__);
    std::set<std::pair<I,I>> oldSlices,loadSlices;
    // A delayed return may land on a queue the following chain reuses.
    // Test the tight schedule, then shorten the advance so that even the
    // last superlane has drained and its queue can refill. This can only
    // increase the separation of the two domains. Keep their internal
    // timing, the stop-to-Compute distance and all local routes intact.
    const I guard=std::max(physicalStreamFlight(),physicalIcuRefill());
    const I skew=s.target.throughput().tile_rows-1;
    I granted=advance;
    std::map<Port,I> busy;
    for(const auto &a:mem) {
      if(a.tick>=through)break;
      if(a.end+drain<=cut)continue;
      const bool old=a.tick<stop;
      const I t=a.tick-(old?0:advance);
      if(old) {
        auto &release=busy[a.port()];
        release=std::max(release,a.end+(a.delayed?3:1)*skew+guard);
      } else if(auto it=busy.find(a.port());it!=busy.end()) {
        granted=std::min(granted,a.tick-it->second);
        if(granted<=0)return reject(__LINE__);
      }
      if(!a.read) {
        if(!old || a.delayed || a.sr<40 || a.sr>=48 || a.ii!=1 ||
           a.op->hasAttr("address_binding") ||
           llvm::cast<Mem>(a.op).getOpcode()!="write")return reject(__LINE__);
        const I unit=2*a.side+(a.sr<44);
        auto q=before->second.find(unit);
        const I start=prior+WS::resultOffset()+WS::writeOffset(a.slice);
        if(q==before->second.end() || mode(q->second)!="acc_out" ||
           a.tick<start || a.end>start+rows)return reject(__LINE__);
        continue;
      }
      if(!a.delayed)return reject(__LINE__);
      if(a.sr==30 || a.sr==31 || a.sr==22 || a.sr==23) {
        // Old and new activation trains join exactly at the MXM input.
        // Check the real launch distance for both halves on both sides.
        if(t+WS::hop(a.slice)!=prior+(old?0:rows) || a.n!=rows || a.ii!=1 ||
           integer(a.op,"address_stride")!=1 || a.op->hasAttr("address_binding") ||
           !(old?oldX:newX).erase({a.side,a.sr}))return reject(__LINE__);
        if(old)oldSlices.emplace(a.side,a.slice);
      } else {
        const bool scale=(a.sr==28 || a.sr==29) && a.op->hasAttr("graph_scale_home") && a.n==1;
        const bool weight=(a.sr==24 || a.sr==26) && a.op->hasAttr("address_binding") &&
                          a.op->hasAttr("weight_page") && a.n*a.ii==width;
        if(old || (!scale && !weight))return reject(__LINE__);
        loadSlices.emplace(a.side,a.slice);
      }
    }
    if(!oldX.empty() || !newX.empty() ||
       llvm::any_of(oldSlices,[&](auto key){return loadSlices.count(key);}))return reject(__LINE__);
    if(trace && granted<advance)llvm::errs()<<"ACC cut queue limit "<<stop
      <<" advance "<<granted<<" of "<<advance<<"\n";
    return granted;
  };
  I total=0,hits=0;
  for(auto &[stop,delta]:shifts) {
    const I advance=advanceAt(stop,waves.lower_bound(stop));
    hits+=advance>0;
    total+=advance;
    delta=total;
  }
  if(!total)return;
  auto map=[&](I t)->I {
    auto it=shifts.upper_bound(t);
    return it==shifts.begin()?t:t-std::prev(it)->second;
  };
  // A new phase belongs to a complete WS operation, not to an ACC row
  // or a particular MEM page. Prove the resulting timeline per unit.
  std::map<I,I> lastEnd;
  std::map<std::pair<I,bool>,I> release;
  std::map<Op,bool> phases;
  bool phase=false;
  for(auto &[time,wave]:waves) {
    const I compute=map(time);
    for(auto [unit,q]:wave) {
      const I start=map(at(q));
      if(compute-start!=integer(q,"compute_offset") || compute<lastEnd[unit] ||
         start+WS::loadOffset+I(ftlpu::rtl::Config::dequant_stages)<release[{unit,phase}])return;
      lastEnd[unit]=release[{unit,phase}]=compute+rows;
      phases[q]=phase;
    }
    phase=!phase;
  }
  std::map<Port,I> last;
  for(const auto &a:mem) {
    I &end=last[a.port()];
    const I start=map(a.tick);
    if(start<end)return;
    end=start+(a.end-a.tick);
  }
  for(auto [q,b]:phases)q->setAttr("buffer",s.b.getBoolAttr(b));
  for(auto &op:s.function.front()) {
    if(auto line=llvm::dyn_cast<Line>(op)) {
      const I end=map(integer(&op,"end"));
      const bool hold=line.getName().starts_with("c2c.window.binding:");
      s.set(&op,"start",hold?end-1:map(integer(&op,"start")));
      s.set(&op,"end",end);
    } else if(op.hasAttr("cycle"))s.set(&op,"cycle",map(at(&op)));
  }
  for(auto records:{&nodeRanges,&physicalPlacements,&s.transportDomains})
    for(auto &r:*records)if(auto obj=r.getAsObject())
      for(auto field:{"start","serial_start","nominal_start","nominal_end","end"})
        if(auto t=obj->getInteger(field))(*obj)[field]=map(*t);
  s.cursor=map(s.cursor);
  if(trace)llvm::errs()<<"long ACC cuts "<<hits<<" advance "<<total<<"\n";
#endif
}
