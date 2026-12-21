// Replay an emitted NVX2 packet on MAX. Only the launch origin changes.
// The operand patterns exercise the intermediate BF16 boundary and signed zero.
#include <bit>
#include <fstream>
#include <vector>
#include "ftlpu/system/c2c_dma_system.hpp"
#include <cmath>
#include <iostream>
#include <memory>
using namespace ftlpu;
void check(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}
// Host-generated fixture coefficients; execution never calls libm.
void luts(VxmSlice &v) {
  for (unsigned i = 0; i < 64; ++i) {
    const double x = -0.5 + double(i) / 64, m = 1. + double(i) / 64;
    v.configure_native_lut(0, i, std::llround(std::exp(x) * (1ull << 25)),
                           0xb800, 0x2400);
    v.configure_native_lut(
        1, i,
        (std::uint64_t(std::llround(32768 / (m * m))) << 16) |
            std::uint64_t(std::llround(32768 / m)));
    const double n = 1. + double(i % 32) / 32, odd = i / 32 ? 2. : 1.;
    v.configure_native_lut(
        2, i,
        (std::uint64_t(
             std::llround(32768 / (2 * std::sqrt(odd) * n * std::sqrt(n))))
         << 16) |
            std::uint64_t(std::llround(32768 / std::sqrt(odd * n))));
    v.configure_native_lut(
        3, i,
        (std::uint64_t(std::llround(std::log(m) * (1ull << 28))) << 22) |
            std::uint64_t(std::llround((1ull << 21) / m)));
  }
}

using O=rtl::VxmOperation;
using F=rtl::Format;
static uint16_t x(unsigned r,unsigned t,unsigned l, unsigned k){
  if (!t && !l && r==0) return k ? 0x3f87 : 0xbf80;
  if (!t && !l && r==1) return k ? 0x3f80 : 0x8000;
  if (!t && !l && r==2) return k ? 0xbf80 : 0;
  const auto pattern=unsigned(r*5+t*3+l*7+k*11);
  return uint16_t((pattern%2?0x8000:0) | (0x3e80+(pattern%640)));
}
static unsigned expected(unsigned r,unsigned t,unsigned l,const rtl::LaneLuts &lut) {
  const auto input=rtl::vxmath::widen(x(r,t,l,0),F::Bf16);
  const auto up=rtl::vxmath::widen(x(r,t,l,1),F::Bf16);
  bool fault=false;
  const auto mul=rtl::fp::multiply,add=rtl::fp::add;
  auto e=rtl::VxmArithmetic::exp(F::Fp32,mul(rtl::vxmath::basic(O::Max,F::Fp32,input^0x80000000,input),0xbf000000),lut[0],fault);
  auto sq=mul(e,e),d=add(sq,0x3f800000);
  auto z=rtl::VxmArithmetic::reciprocal_or_rsqrt(false,F::Fp32,d,lut[1],fault);
  auto inv=mul(add(0x40000000,mul(z,d)^0x80000000),z);
  auto n=rtl::vxmath::basic(O::Max,F::Fp32,mul(input,sq),input);
  auto result=rtl::fp::bf16(add(mul(n,inv),0),true);
  check(!fault,"reference lookup");
  return rtl::fp::bf16(mul(rtl::vxmath::widen(result,F::Bf16),up),true);
}
int main(int argc, char **argv) try {
  auto sys=std::make_unique<TspSliceSystem>();
  auto &icu=sys->icu();
  auto &v=sys->vxm_unit();luts(v);
  for(unsigned i=0;i<16;++i)sys->configure_vxm_input_group_source(i,i<8?Hemisphere::East:Hemisphere::West);
  for(unsigned i=0;i<8;++i)sys->configure_vxm_output_block_destination(i,i<4?Hemisphere::West:Hemisphere::East);
  check(argc==2,"pass the linked nvx2_0.imem.bin path");
  std::ifstream f(argv[1],std::ios::binary|std::ios::ate);
  const auto bytes=f.tellg();
  check(f && bytes>0 && bytes%4==0,"IMEM length");
  std::vector<std::uint32_t> image(static_cast<std::size_t>(bytes)/4);
  f.seekg(0);
  check(bool(f.read(reinterpret_cast<char *>(image.data()),bytes)),"IMEM read");
  const auto linked=decode_vxm_program_image(image).first;
  const auto &cmd=linked.runs.at(0).command;
  constexpr unsigned count=320, ii=8;
  check(cmd.columns && cmd.resident.count==count && cmd.resident.interval==ii,"MAX frame");
  auto raw=encode_vxm_program_image({{{0,cmd,false}}});
  auto [program,rows]=decode_vxm_program_image(raw);
  icu.install_vxm_program(program,rows);
  icu.launch_vxm_program();
  auto &east=sys->mem_array(Hemisphere::East),&west=sys->mem_array(Hemisphere::West);
  const unsigned slices[]={3,4,38,39,19,20};
  for(unsigned j=0;j<6;++j){
    const unsigned slice=slices[j];const bool read=j<4;
    const auto side=read?Hemisphere::East:Hemisphere::West;
    const auto q=InstructionControlUnit::mem_queue(side,slice,1);
    if(read)for(unsigned r=0;r<count;++r)for(unsigned t=0;t<hw::kTileRows;++t)for(unsigned l=0;l<hw::kLanesPerTile;++l)
       east.set_sram_lane_byte(slice,1,t,r,l,uint8_t(x(r,t,l,j/2)>>(8*(j%2))));
    const unsigned at=read?35-slice/4:87+slice/4;
    icu.enqueue_mem_macro(q,{at,1,1,1,count,ii,1,IcuInductionTarget::MemAddress},
            read?MemInstruction::Read(0,StreamId::West(j)):MemInstruction::Write(0,StreamId::East(j-4)));
  }
  icu.prime_raw_macro_frontends();
  unsigned arith=0,valid=0,done=0,accepted=0;
  for(unsigned t=0;t<150+hw::kTileRows+count*ii;++t){
    sys->tick({});
    for(unsigned sl=0;sl<hw::kTileRows;++sl){
      arith+=std::popcount(v.arithmetic_stages(sl));
      const auto &o=v.tile_output(sl);
      if(o.consume[0]) {
        check(o.consume[1]&&o.consume[2]&&o.consume[3]&&t>=36+sl&&(t-sl-36)%ii==0,"bad SR read");
        ++accepted;
      }
      if(o.done){check(t==86+(count-1)*ii+sl,"bad completion");++done;}
      for(const auto &w:v.outputs_at(sl)){
        check(w.stream==0 && w.byte_count==2 && t>=86+sl && (t-sl-86)%ii==0,"bad output");
        ++valid;
      }
    }
  }
  check(v.idle()&&icu.program_queues_done(),"drain");
  check(arith==count*15*hw::kTileRows&&accepted==count*hw::kTileRows&&valid==accepted&&done==hw::kTileRows,"issue count");
  for(unsigned r=0;r<count;++r)for(unsigned t=0;t<hw::kTileRows;++t)for(unsigned l=0;l<hw::kLanesPerTile;++l){
    auto result=expected(r,t,l,v.native_tile(t).lane_luts(l));
    unsigned actual=west.sram_lane_byte(19,1,t,r,l)|(unsigned(west.sram_lane_byte(20,1,t,r,l))<<8);
    if(!t && !l && r<3){
      std::cout<<"gate="<<std::hex<<x(r,t,l,0)<<" up="<<x(r,t,l,1)
               <<" expected="<<result<<" actual="<<actual<<std::dec<<'\n';
      if(!r) check(actual==0xbe92,"missing intermediate BF16 RNE");
    }
    if(result!=actual){std::cerr<<"row="<<r<<" sl="<<t<<" lane="<<l<<" expected="<<result<<" actual="<<actual<<'\n';return 3;}
  }
  std::cout<<"TSP raw NVX2 "<<raw.size()<<" words -- E(3,4,38,39) -> W(19,20) bank1, issue="<<arith<<" valid="<<valid<<" done="<<done<<" -- passed\n";
  return 0;
} catch(const std::exception &e) {std::cerr<<"FAIL "<<e.what()<<'\n';return 2;}
