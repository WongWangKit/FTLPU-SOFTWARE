// Match the actual active MXMs on both halves of each ACC chain. A
// single E0 column is allowed only in the last context, with a full
// successor chain after the wave. No operation is synthesized for an
// idle MXM. The first half remains available for resident heads.
if(mixed) {
  const I contexts=s.target.throughput().mxm_accumulator_blocks;
  const I units=perSide*s.target.memory().hemispheres;
  auto completeWave=[&](size_t first) {
    I depth[2]={0,0};
    I finalWidth=units;
    // Verify the independent full chain as well if the last context
    // contains only E0. It must open and close on the first ACC row.
    I length=2*contexts;
    for(I i=0;i<length;++i) {
      const auto &p=pages[first+i];
      if(p.begin<=lastDrain || !pure(p))return false;
      const bool independent=i>=2*contexts;
      const bool closing=independent?i==2*contexts+1:i>=contexts;
      const I base=independent?0:(i%contexts)*rows;
      std::vector<std::vector<Op>> trains(units);
      for(auto op:p.tiles) {
        const I u=integer(op,"unit_id");
        if(u<0 || u>=units || integer(op,"tokens")!=rows ||
           integer(op,"accumulator_row")!=base || flag(op,"bf16_output") ||
           op->hasAttr("second_scale_at"))return false;
        trains[u].push_back(op);
      }
      I width=units;
      if(!independent && i%contexts==contexts-1 && !trains.front().empty() &&
         trains.front().size()==p.tiles.size() && first+2*contexts+2==pages.size())
        width=1;
      if(i==contexts-1) {
        finalWidth=width;
        if(width!=units)length+=2;
      }
      if(i==2*contexts-1 && width!=finalWidth)return false;
      for(I u=0;u<width;++u) {
        auto &train=trains[u];
        if(train.size()<2)return false;
        if(!depth[closing])depth[closing]=I(train.size());
        if(I(train.size())!=depth[closing])return false;
        llvm::sort(train,[&](Op a,Op b){return compute(a)<compute(b);});
        for(size_t k=0;k<train.size();++k) {
          const auto expected=!closing && !k?"store":
                              closing && k+1==train.size()?"acc_out":"acc_store";
          if(backend(train[k])!=expected)return false;
          if(k && (compute(train[k])<compute(train[k-1])+rows ||
                    flag(train[k],"buffer")==flag(train[k-1],"buffer")))return false;
        }
      }
    }
    return true;
  };
  if(units>0 && contexts>1 && rows>0 && rows%2==0)
    for(size_t first=0;first+2*contexts<=pages.size();++first) {
      if(!completeWave(first))continue;
      // The first page owns the overlap with the last resident heads.
      // Keep its compute and activation train inside that page.
      for(I i=1;i<=contexts;++i)separateCuts.insert(first+i);
      for(I i=contexts+1;i<2*contexts;++i)groupedCuts.insert(first+i);
      first+=2*contexts-1;
    }
}
