#pragma once
#include "ftlpu/compiler/Dialect/Plan/Analysis/row_tile_plan.hpp"
#include "ftlpu/software/runtime/row_view.hpp"
#include <array>
#include <map>
#include <set>
#include <vector>

namespace ftlpu::compiler::plan {

// An affine copy between two logical rank-2 views. A slice of BSHD has
// pitch H*D on its BSHD side and D on its single-head side. Offsets are
// in elements, never bytes or padded MEM rows. Physical binding still
// has to prove every transported word at the scheduled device boundary.
using RowView = ftlpu::row_stripe::RowView;
struct RowLink {
  using I = RowView::I;
  I producer, operand, rows, columns;
  RowView from, to;
  void validate(I caller, I sourceSize, I destinationSize) const {
    if (producer<0 || producer>=caller || operand<0 ||
        !from.contains(rows,columns,sourceSize) || !to.contains(rows,columns,destinationSize))
      throw std::invalid_argument("invalid typed row handoff");
  }
};

// The unit of selection is a complete output stripe. A requested stripe
// includes the transitive closure of ALL its operands. Keep full-program
// indices and the original storage slots. A subset may end a lifetime
// earlier, never extend it or renumber a call to fill a gap.
struct RowSelection {
  using I = RowView::I;
  static constexpr I Unused=-2, Output=-1;
  struct Stripe { I call, start, rows, offset; };
  std::vector<I> last;
  std::vector<Stripe> stripes;
  I rows=0, sourceRows=0;
  bool explicitSelection=false;

  // output(i) returns {start,live}, or {0,0} for an intermediate.
  // dependencies(i,visit) must visit every incoming edge of call i.
  template<class OutputAt,class Dependencies>
  RowSelection(I n,I total,const std::vector<I>& requested,
               OutputAt output,Dependencies dependencies)
      : sourceRows(total),explicitSelection(!requested.empty()) {
    if(n<=0 || total<=0)throw std::invalid_argument("empty row output domain");
    last.assign(static_cast<size_t>(n),Unused);
    I next=0;
    std::size_t cursor=0;
    for(I i=0;i<n;++i) {
      auto [start,count]=output(i);
      if(!count)continue;
      if(count<0 || start!=next || count>total-next)
        throw std::invalid_argument("invalid program output order");
      next+=count;
      if(explicitSelection && (cursor>=requested.size() || requested[cursor]!=start))continue;
      stripes.push_back({i,start,count,rows});
      rows+=count;
      last[i]=Output;
      ++cursor;
    }
    if(next!=total || (explicitSelection && cursor!=requested.size()) || stripes.empty())
      throw std::invalid_argument("expected exact ordered output stripe starts");
    for(I i=n;i-- > 0;) {
      if(last[i]==Unused) {
        if(!explicitSelection)throw std::invalid_argument("orphaned row call");
        continue;
      }
      dependencies(i,[&](I producer) {
        if(producer<0 || producer>=i || last[producer]==Output)
          throw std::invalid_argument("invalid row dependency");
        if(last[producer]==Unused)last[producer]=i;
      });
    }
  }
  bool uses(I i) const { return last.at(i)!=Unused; }
};

// Reuse an intermediate only after the last consumer has finished. The
// amount is logical storage, not a reservation of a DDR or SRAM address.
// The same check applies to both chunked pointwise and projection graphs.
struct LogicalRowLifetime {
  using I = RowView::I;
  I bytes=0, last=-1, slot=-1;
};

struct RowLifetimes {
  using I = RowView::I;
  I allocated=0, peak=0;
  std::vector<I> bytes;
  template<class Tasks> static RowLifetimes assign(Tasks &tasks) {
    RowLifetimes result;
    std::map<I, std::set<I>> idle;
    std::multimap<I, I> busy;
    I live=0;
    for (I id=0; id<I(tasks.size()); ++id) {
      auto &t=tasks[id].lifetime;
      while (!busy.empty() && busy.begin()->first < id) {
        auto slot=busy.begin()->second;
        auto n=result.bytes.at(slot);
        idle[n].insert(slot);
        live-=n;
        busy.erase(busy.begin());
      }
      t.slot=-1;
      if (!t.bytes && t.last==-1) continue;
      if (t.bytes<=0 || t.last<=id || t.last>=I(tasks.size()))
        throw std::invalid_argument("orphaned row value or invalid lifetime");
      auto &slots=idle[t.bytes];
      if (slots.empty()) {
        if (t.bytes>std::numeric_limits<I>::max()-result.allocated)
          throw std::overflow_error("logical row allocation overflow");
        t.slot=I(result.bytes.size());
        result.bytes.push_back(t.bytes);
        result.allocated+=t.bytes;
      } else {
        t.slot=*slots.begin();
        slots.erase(slots.begin());
      }
      live+=t.bytes;
      result.peak=std::max(result.peak,live);
      busy.emplace(t.last,t.slot);
    }
    return result;
  }
};

} // namespace ftlpu::compiler::plan
