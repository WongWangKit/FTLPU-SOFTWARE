#include "ftlpu/compiler/Analysis/planar_access.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/relative_word_view.hpp"
#include <cstdlib>
#include <iostream>

using namespace ftlpu::compiler::analysis;
static void check(bool ok,const char *message) {
  if(!ok){std::cerr<<message<<'\n';std::exit(1);}
}
int main() {
  // Cover whole matrix views, sliced heads, repeated tokens, reversed rows,
  // column slices and nested views. Expected addresses come from the source
  // layout equations, independently of the READ3D factorization chosen.
  for(int rows:{2,4,16,32,64})for(int columns:{1,2,4})
    for(int chunk=1;chunk<=rows;chunk*=2)for(int inner:{0,1,-1,4}) {
      std::vector<int64_t> addresses;
      for(int c=0;c<columns;++c)for(int r=0;r<rows;++r)
        addresses.push_back(512+c*192+(r/chunk)*77+(r%chunk)*inner);
      auto plan=planPlanarRead(rows,columns,addresses);
      check(bool(plan),"valid affine view rejected");
      for(int c=0;c<columns;++c)for(int r=0;r<rows;++r)
        check(plan->address(r,c)==addresses[c*rows+r],"view changed physical word");
      if(rows>=4) {
        auto part=slicePlanarRows(*plan,rows/2,rows/2);
        check(bool(part),"aligned nested row view rejected");
        for(int c=0;c<columns;++c)for(int r=0;r<rows/2;++r)
          check(part->address(r,c)==addresses[c*rows+r+rows/2],"nested view changed word");
      }
    }
  check(!planPlanarRead(3,1,{0,1,7}),"nonaffine view accepted");
  check(!planPlanarRead(2,2,{0,1,8,11}),"nonseparable columns accepted");
  check(!planPlanarRead(2,1,{-1,0}),"negative physical row accepted");
  check(!planPlanarRead(0,1,{}),"empty domain accepted");
  auto one=planPlanarRead(2,1,{0,1});
  check(!slicePlanarRows(*one,1,2),"out-of-bounds slice accepted");
  struct Lane { int node, output, index; };
  std::vector<Lane> repeated;
  constexpr int sourceRows[]={6,0,9,2};
  for(int row=0;row<64;++row)
    for(int lane=0;lane<32;++lane)
      repeated.push_back({1,0,sourceRows[row%4]*32+lane});
  auto compact=ftlpu::compiler::plan::compactMxmRows(repeated);
  check(bool(compact),"repeated K32 rows could not be compacted");
  for(int row=0;row<64;++row)
    check(compact->address(row,0)==row%4,"compact domain changed producer row order");
  repeated.back().output=1;
  check(!ftlpu::compiler::plan::compactMxmRows(repeated),
        "non-affine last row accepted after changing one lane's producer output");
  std::vector<Lane> broadcast;
  for(int row=0;row<8;++row)
    for(int lane=0;lane<64;++lane) broadcast.push_back({2,0,17+(row/2)*2});
  auto table=ftlpu::compiler::plan::scalarBroadcastRows(broadcast,8,64,4,16,32);
  check(table && table->singleTable && table->sourceRow==1 && table->headBase==1 &&
        table->repeat==2 && table->stride==2,"wide SXM scalar table geometry");
  for(int lane=0;lane<64;++lane) broadcast[7*64+lane].index=32;
  table=ftlpu::compiler::plan::scalarBroadcastRows(broadcast,8,64,4,16,32);
  check(table && !table->singleTable,"cross-row broadcast must use an explicit gather");
  broadcast.back().output=1;
  check(!ftlpu::compiler::plan::scalarBroadcastRows(broadcast,8,64,4,16,32),
        "a mixed producer word cannot be broadcast");
  std::cout<<"planar access contracts passed\n";
}
