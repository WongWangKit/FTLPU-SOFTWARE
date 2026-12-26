// With physical tap registers, a reduction can only sample the exact
// arrival edge. Allocate columns after the physical queues are known.
// Keep the producer contiguous so that all original samples, including
// the mirror, are unchanged. The two feedback issue times must differ
// by a single edge. Crossing the 15 -> 0 return between them is illegal.
// The row subtraction may later consume both operands from the west,
// where the first of the two sum lanes retires a cycle earlier. Keep
// its single-row write outside the entire mirrored input read, including
// the last superlane and ICU refill. Only the physical feedback distance
// can provide the extra time. No operand can wait at the destination.
if(!single && red[1].op==Alu::Add && src[0].op==Alu::Subtract) {
  for(auto &[_,dst]:writes)if(dst.getHemisphere())
    for(auto it=issued.lower_bound(start);it!=issued.lower_bound(cut);++it) {
      auto m=llvm::dyn_cast<Mem>(it->second);
      if(m && !m.getHemisphere() && m.getOpcode()=="read" &&
         m.getSlice()==dst.getSlice() && m.getBank()==dst.getBank())
        gain=std::min<I>(gain,integer(dst,"cycle")-
            (it->first+integer(m,"repeat_count")+skew+physicalIcuRefill()));
    }
}
if(gain<=0)return;
const I latest=I(red[2].issue)+cut-start-gain;
if(red[2].issue!=red[1].issue+1 || base<2 || src[west].output!=Format::Fp32)
  return;
const auto columns=src;
ftlpu::VxmColumnProgram chosen{};
I bestGain=0,bestCost=0;
for(unsigned origin=0;origin+base<=16;++origin) {
  const unsigned product=west+origin;
  I load=0;
  for(unsigned j=0;j<base;++j)
    if(columns[j].active)load+=columnUse[origin+j];
  for(unsigned feedback=0;feedback<16;++feedback) {
    const unsigned rank=(16+feedback-origin)%16;
    if(rank<base || (!single && (rank==base || feedback==0)))continue;
    const I edge=I(ftlpu::vxm_column_result(src[west]))+
                 ftlpu::vxm_column_distance(product,feedback);
    if(edge<latest)continue;
    const I saving=gain-(edge-latest);
    const I cost=load+columnUse[feedback]+(single?0:columnUse[feedback-1]);
    if(saving<=0 || saving<bestGain || (saving==bestGain && cost>=bestCost))continue;
    ftlpu::VxmColumnProgram trial{};
    trial.first_column=origin;
    for(unsigned j=0;j<base;++j)if(columns[j].active) {
      auto &c=trial.columns[origin+j];
      c=columns[j];
      for(auto *operand:{&c.lhs,&c.rhs})
        if(operand->source==Source::Column)operand->index+=origin;
      // A legacy implicit LUT opcode is defined by the original
      // physical column. Pin its meaning before relocating that column.
      if(c.op>=Alu::Special0 && c.special_function==ftlpu::VxmColumn::implicit_function) {
        c.special_function=ftlpu::vxm_column_lut(j,c.op);
        c.op=Alu::Special0;
      }
    }
    if(single)trial.columns[product].emit=false;
    for(unsigned j=single?2u:1u;j<=2;++j) {
      const unsigned idx=feedback+j-2;
      auto &c=trial.columns[idx];
      c=red[j];
      c.issue=unsigned(edge+j-2);
      c.lhs={Source::Column,product,Format::Fp32};
      c.rhs.index=idx;
      c.output_pair+=2;
    }
    bestGain=saving;
    bestCost=cost;
    chosen=trial;
  }
}
if(!bestGain)return;
gain=bestGain;
graph=chosen;
