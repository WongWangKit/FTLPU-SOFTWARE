// Rotate complete, independent output bands, never K blocks inside a
// reduction. If a final single-unit tail fits the last private ACC,
// expose those idle units early and close on a full-width chain.
if((p.groupedHeadPipeline || p.groupedOutputPipeline) && p.columnFlash && p.columnQK && p.splitMxmResults) {
  const I contexts=p.target.throughput().mxm_accumulator_blocks;
  if(contexts>1)for(I begin=count;begin+2*contexts<=total;) {
    V wave;
    for(I part=0;part<2;++part)
      for(I lane=0;lane<contexts;++lane)
        wave.push_back(order[begin+2*lane+part]);
    if(p.groupedOutputPipeline && begin+2*contexts+2==total) {
      V mixed=wave;
      for(I part=0;part<2;++part) {
        mixed.push_back(mixed[(part+1)*contexts-1]);
        mixed[(part+1)*contexts-1]=order[begin+2*contexts+part];
      }
      if(groupedOutputChains(p,mixed,false)) {
        std::copy(mixed.begin(),mixed.end(),order.begin()+begin);
        break;
      }
    }
    if(!groupedOutputChains(p,wave,false)) {
      ++begin;
      continue;
    }
    std::copy(wave.begin(),wave.end(),order.begin()+begin);
    begin+=2*contexts;
  }
}
