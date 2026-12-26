// The column train has two full FP32 planes, three row reductions,
// and a BF16 result. A single first-fit order would put the next pair
// of scales on the queues still feeding both probability transposes.
// Build disjoint queue preferences from the physical score frontier.
// Probing never reserves a resource; the original request is unchanged.
auto columnHome=[&]() -> std::optional<fc::analysis::MemoryResourceRegion> {
  const I word=s.target.memory().bytes_per_word;
  const I depth=std::min(s.target.memory().words_per_bank,s.target.memory().sram_depth_rows);
  const I bytes=4;
  auto marked=[&](I j) {
    if(j<=first || j>=I(planner.nodes.size()))return false;
    const auto &n=planner.nodes[j];
    return n.function && n.function->hasAttr("ftlpu.column_compact_issue") &&
           n.residentComputeRegion && !n.gatheredFifo && n.outputs.size()==1;
  };
  I begin=index;
  while(marked(begin-1))--begin;
  I end=begin;
  while(marked(end))++end;
  if(end-begin!=6 || end>=I(planner.nodes.size()) || !planner.nodes[end].gatheredFifo ||
     index>end || depth<word || request.candidates.empty())return {};
  for(I i=0;i<6;++i) {
    const auto &x=planner.nodes[begin+i].outputs.front();
    if(x.dtype!=(i==5?"bf16":"f32") || x.shape.size()!=2 ||
       x.shape[0]*x.shape[1]!=word*(i==1 || i==3 || i==4?1:word))return {};
  }
  const I role=index-begin;

  // Map a row or tile to a group of four consecutive byte planes.
  // Prefer the accumulator-free bank, excluding all dynamic page queues.
  // Identify the long free regions and the remaining row-sized holes
  // from actual allocations live when score issue begins.
  V tiles,scalars;
  for(I start=0;start+bytes<=s.target.memory().slices_per_hemisphere;start+=bytes) {
    bool forbidden=false;
    for(I b=0;b<bytes;++b)
      if(weightSlotSlices.count(start+b) || dynamicPageSlices.count(start+b))forbidden=true;
    if(forbidden)continue;
    I free=0,low=0;
    std::vector<Key> ranges;
    for(const auto &[id,home]:cache) {
      if(id.first>=first || !last.count(id) || last.at(id)<first || !home ||
         !home.get("slices") || !home.get("base_row") || !home.get("instruction_count") ||
         (field(home,"bank") && !field(home,"bank_tile_rows")))continue;
      if(llvm::none_of(slices(home),[&](I sl){return start<=sl && sl<start+bytes;}))continue;
      ranges.emplace_back(field(home,"base_row"),field(home,"base_row")+field(home,"instruction_count"));
    }
    llvm::sort(ranges);
    for(auto [l,h]:ranges) { free=std::max(free,l-low);low=std::max(low,h); }
    free=std::max(free,depth-low);
    // Two live numerators may share a queue group at disjoint rows.
    // Leave a third word for the reduction or scale. A fourth word is
    // not required when a lookahead panel occupies the high rows.
    const I spans=planner.groupedOutputPipeline && planner.scoreLookahead?3:4;
    if(free>=std::min<I>(depth,spans*word))tiles.push_back(start);
    else if(free>0)scalars.push_back(start);
  }
  if(tiles.size()<3 || scalars.size()<3)return {};
  // The two FP32 intermediates may be reused on opposite hemispheres.
  // The probabilities both feed the same SXM and need separate pairs.
  // The transposed outputs live through PV and must not delay either
  // the next probability write or the next pair of scales. Use a circular
  // sequence of pairs, spilling into scalar banks before tile banks.
  I ordinal=0;
  for(I i=begin-1;i>first+6 && planner.nodes[i].gatheredFifo;i-=7) {
    bool full=true;
    for(I k=1;k<=6;++k)full&=marked(i-k);
    if(!full)break;
    ++ordinal;
  }
  // In the first wave the entire value panel may still be draining.
  // Prefer the cold FIFO pair below the projection returns.
  bool initial=true;
  for(I i=first;i<begin && initial;++i)if(planner.nodes[i].planarBf16Product &&
       planner.nodes[i].outputs.front().dtype=="bf16")initial=false;
  if(role==6 && initial)return {};
  if(role==6) {
    auto trial=request;
    trial.prefer_tight_fit=false;
    std::erase_if(trial.candidates,[&](const auto &c){
      return c.banks.size()!=1 || c.banks.front()!=0 || c.slices.size()!=2 ||
             llvm::none_of(scalars,[&](I sl){return sl<=c.slices.front() && c.slices.back()<sl+bytes;});
    });
    if(trial.candidates.empty())return {};
    const I slot=(ordinal/2)%scalars.size();
    const I pair=scalars[scalars.size()-1-slot]+2*(ordinal%2);
    std::stable_partition(trial.candidates.begin(),trial.candidates.end(),
       [&](const auto &c){return c.slices.front()==pair;});
    // The closing wave of independent scores has all its QK panels in
    // flight. Keep P panels alive across sibling PV groups by circularly
    // offsetting the input buffers, rather than forcing the same address
    // to be consumed before another group may normalize its scores.
    if(planner.groupedOutputPipeline && planner.scoreLookahead) {
      I remaining=0;
      for(I i=index+1;i<I(planner.nodes.size());++i)
        if(planner.nodes[i].planarBf16Product) {
          if(planner.nodes[i].outputs.front().dtype=="f32") { remaining=0;break; }
          ++remaining;
        }
      if(remaining && depth>=2*word) {
        const I lane=wideWaveCapacity();
        auto ring=trial;
        const I slot=((remaining-1)/lane)%(depth/word);
        for(auto &c:ring.candidates)c.min_row=std::max<I>(c.min_row,slot*word);
        if(auto home=resources.allocate(ring))return home;
      }
    }
    return resources.allocate(trial);
  }
  // Before the first softmax on four heads, the previous PV's inputs
  // can remain live through the last narrow projection. Preserve their
  // addresses, and lease fresh rows for both exponential trains.
  if (!initial && planner.groupedOutputPipeline && planner.scoreLookahead &&
      tiles.size()>=4 && scalars.size()>=3 && ordinal<4 && (role==1 || role==2)) {
    I products=0;
    for(const auto &[j,l]:wideProductLanes)
      if(j<index && planner.nodes[j].outputs.front().dtype=="bf16")++products;
    if(products==wideWaveCapacity()) {
      auto region=request;
      region.prefer_tight_fit=false;
      I group=role==1?scalars[scalars.size()-2+ordinal/2]:
                         ordinal<2?tiles.front():tiles.back();
      std::erase_if(region.candidates,[&](const auto &c) {
        return c.slices.size()!=bytes || c.slices.front()!=group ||
               c.banks.size()!=1 || c.banks.front()!=0;
      });
      for(auto &c:region.candidates)
        c.min_row=std::max<I>(c.min_row,role==1?depth-1:
                     ordinal<2?word+word/(wideWaveCapacity()+1):word/2);
      if(!region.candidates.empty())if(auto home=resources.allocate(region))return home;
    }
  }
  // Reserve two independent pairs of numerator and reciprocal queues
  // for an entire four-head normalization. The second probability may
  // reuse a scale after its last use, but not either live numerator.
  const bool paired=!initial && planner.scoreLookahead && tiles.size()>=4 && (ordinal/2)%2;
  // Delay-3 Q/K readers often occupy the first two scalar groups for
  // a whole tile.  The second SUM can use the last row of the first
  // probability group until its two inverse reads complete.  The
  // second inverse can then reuse the first SUM's retired queue.
  // Probe only that row, preserving all lower FIFO rows and the
  // original preferences if either queue is busy.
  // The first reduction pair is read back while following direct
  // products access the center activation ports. Use a high single
  // row on the opposite pair's exponent group where possible.
  if(!initial && !paired && planner.groupedOutputPipeline && planner.scoreLookahead &&
      tiles.size()>=4 && role==3 && request.rows==1) {
    I previous=0;
    for (const auto &[id,lane]:wideProductLanes)
      if(id<index && planner.nodes[id].outputs.front().dtype=="bf16") ++previous;
    const I width=wideWaveCapacity();
    if(previous>=width*width && previous<width*(width+2)) {
      auto alt=request;
      std::erase_if(alt.candidates, [&](const auto &c) {
        return c.banks.size()!=1 || c.banks.front()!=0 || c.slices.size()!=bytes ||
               c.slices.front()!=tiles.back() || c.slices.back()!=tiles.back()+bytes-1;
      });
      for (auto &c:alt.candidates)c.min_row=std::max<I>(c.min_row,depth-1);
      if(!alt.candidates.empty())
        if(auto home=resources.allocate(alt))return home;
    }
  }
  if(paired && (role==3 || role==4) && request.rows==1) {
    I prior=0;
    for (const auto &[id,lane]:wideProductLanes)
      if (id<index && planner.nodes[id].outputs.front().dtype=="bf16") ++prior;
    const I alt=role==3 ? (planner.groupedOutputPipeline && prior==2*wideWaveCapacity() ?
        scalars[scalars.size()-2]:tiles[tiles.size()/2]) : scalars[1];
    auto probe=request;
    probe.prefer_tight_fit=false;
    std::erase_if(probe.candidates,[&](const auto &c) {
      return c.banks.size()!=1 || c.banks.front()!=0 || c.slices.size()!=bytes ||
             c.slices.front()!=alt || c.slices.back()!=alt+bytes-1;
    });
    for(auto &c:probe.candidates)c.min_row=std::max<I>(c.min_row,depth-1);
    if(!probe.candidates.empty())if(auto free=resources.allocate(probe))return free;
  }
  // Before the four-head fold can remove the scale matrix, dual issue must
  // be legal. Both score reads are East. When either occupies the normal
  // scale queue, try the same slices in the other bank for this pair only.
  if (paired && role == 0 && request.rows == word && planner.groupedOutputPipeline) {
    const I lead = begin - (ordinal % 2) * 7;
    const bool occupied = llvm::any_of(wideProductLanes, [&](const auto &entry) {
      const I id = entry.first;
      if (id >= lead || !entry.second.direct ||
          planner.nodes[id].outputs.front().dtype != "f32") return false;
      const Key key{id, 0};
      auto it = cache.find(key);
      if (!last.count(key) || (last.at(key) != lead && last.at(key) != lead + 7) ||
          it == cache.end() || !it->second || field(it->second, "bank") ||
          text(it->second, "hemisphere") != "east") return false;
      return llvm::any_of(slices(it->second), [&](I sl) {
        return tiles[1] <= sl && sl < tiles[1] + bytes;
      });
    });
    if (occupied) {
      auto alternate = request;
      alternate.prefer_tight_fit = false;
      std::erase_if(alternate.candidates, [&](const auto &c) {
        return c.banks.size() != 1 || c.banks.front() != 1 ||
               c.slices.size() != bytes || c.slices.front() != tiles[1] ||
               c.slices.back() != tiles[1] + bytes - 1;
      });
      for (auto &c : alternate.candidates)
        c.min_row = std::max<I>(c.min_row, depth - word);
      if (!alternate.candidates.empty())
        if (auto choice = resources.allocate(alternate)) return choice;
    }
  }
  const I start=paired && role==2 ? tiles.back() :
      paired && role==1 ? scalars.back() :
      (paired || initial) && role==4 ? scalars.front() :
      paired && role==5 ? tiles[1] :
      role==0?tiles[1]:role==2?tiles.front():role==5?tiles[tiles.size()/2]:
      role==1?scalars[0]:role==3?scalars[1]:scalars[2];
  auto trial=request;
  trial.prefer_tight_fit=false;
  std::erase_if(trial.candidates,[&](const auto &c) {
    return c.banks.size()!=1 || c.banks.front()!=0 || c.slices.empty() ||
           c.slices.front()<start || c.slices.back()>=start+bytes;
  });
  if(trial.candidates.empty())return {};
  // A single feedback row must be accessible before the last slices
  // of the rotary projection have retired. Prefer the end of a bank
  // above the full blocks, even when a lower recycled row is free.
  if(paired && (role==2 || role==5)) {
    auto high=trial;
    for(auto &c:high.candidates)c.min_row=std::max<I>(c.min_row,depth-2*word);
    if(auto free=resources.allocate(high))return free;
  }
  if((role==3 || role==4 || role==1) && request.rows==1) {
    auto high=trial;
    for(auto &c:high.candidates)c.min_row=std::max<I>(c.min_row,depth-1);
    if(auto free=resources.allocate(high))return free;
  }
  if(role==5) {
    std::stable_partition(trial.candidates.begin(),trial.candidates.end(),[&](const auto &c){
      return c.slices.front()==start+I(c.slices.size())*(ordinal%2);
    });
  }
  return resources.allocate(trial);
};
if(auto home=columnHome())return home;
