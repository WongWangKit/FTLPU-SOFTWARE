#pragma once
#include "ftlpu/compiler/Dialect/Plan/Analysis/row_program.hpp"

namespace ftlpu::compiler::plan {

// Static, noncausal BSHD. Each K and V projection runs once. All core
// readers consume the entire key axis. The context need only survive
// until the corresponding output stripe, with no cross-head arithmetic.
struct ProjectedAttentionProgram {
  using I = RowView::I;
  enum Kind { Query, Key, Value, Context, Output };
  struct Task {
    Kind kind;
    I row, rows, head;
    std::vector<RowLink> links;
    LogicalRowLifetime lifetime;
  };
  I rows,heads,width,stripe,group;
  std::vector<Task> tasks;
  RowLifetimes storage;

  // A wave holds consecutive groups of query rows and all their context
  // results. Recompute every edge, owner and last reader after ordering.
  // One group is the original traversal, including its historical IDs.
  I wave=1;

  static ProjectedAttentionProgram make(I rows,I heads,I width,I stripe,I group,I wave=1) {
    if(rows<=0 || rows>(I(1)<<31) || heads<1 || heads>65536 || width<1 || width>65536 ||
       stripe<1 || group<1 || stripe>65536 || group>65536 ||
       (group<rows && group%stripe) || heads*width>std::numeric_limits<I>::max()/2/rows)
      throw std::invalid_argument("invalid row or head domain");
    const I pieces=RowTileProblem::ceilDiv(rows,stripe);
    const I waves=RowTileProblem::ceilDiv(rows,group);
    if(wave<1 || wave>64 || wave>waves)
      throw std::invalid_argument("invalid row session wave");
    // Guard the actual graph size before allocating or enumerating any
    // edges. In particular do not materialize an S by S attention mask.
    if(pieces>65536 || waves>65536 || 4*pieces+waves*heads>1048576 ||
       2*heads*pieces*(waves+1)>4194304)
      throw std::invalid_argument("too many explicit row views");
    ProjectedAttentionProgram p{rows,heads,width,stripe,group,{},{},wave};
    const I span=heads*width;
    auto length=[&](I row){return std::min(stripe,rows-row);};
    auto add=[&](Kind op,I row,I n,I head=-1) {
      const I bytes=(op==Output?0:2*n*(op==Context?width:span));
      p.tasks.push_back({op,row,n,head,{}, {bytes}});
      return I(p.tasks.size())-1;
    };
    auto link=[&](I from,I to,I index) {
      auto &source=p.tasks.at(from);
      auto &dest=p.tasks.at(to);
      const I size=source.lifetime.bytes/2;
      const bool collect=dest.kind==Output;
      const I pitch=collect?span:width;
      const I start=collect || index==0 ? dest.row : 0;
      const I target=(collect || index==0 ? dest.rows : rows)*pitch;
      const I n=collect?dest.rows:source.rows;
      RowView read=collect ? RowView{(dest.row-source.row)*width,width} : RowView{dest.head*width,span};
      RowView write=collect ? RowView{source.head*width,span} : RowView{(source.row-start)*width,width};
      RowLink route{from,index,n,width,read,write};
      route.validate(to,size,target);
      dest.links.push_back(route);
      source.lifetime.last=to;
    };
    std::vector<I> keys,values;
    for(I i=0;i<rows;i+=stripe) {
      keys.push_back(add(Key,i,length(i)));
      values.push_back(add(Value,i,length(i)));
    }
    for(I first=0;first<rows;first+=wave*group) {
      const I groups=std::min(wave,RowTileProblem::ceilDiv(rows-first,group));
      std::vector<std::vector<I>> queries(groups),contexts(groups);
      for(I j=0;j<groups;++j) {
        I start=first+j*group;
        for(I i=start;i<std::min(rows,start+group);i+=stripe)
          queries[j].push_back(add(Query,i,length(i)));
      }
      for(I head=0;head<heads;++head) {
        for(I j=0;j<groups;++j) {
          const I start=first+j*group;
          const I id=add(Context,start,std::min(group,rows-start),head);
          for(I q:queries[j]) link(q,id,0);
          for(I k:keys) link(k,id,1);
          for(I v:values) link(v,id,2);
          contexts[j].push_back(id);
        }
      }
      for(I j=0;j<groups;++j) for(I q:queries[j]) {
        const I row=p.tasks[q].row;
        const I id=add(Output,row,length(row));
        for(I ctx:contexts[j]) link(ctx,id,0);
      }
    }
    p.storage=RowLifetimes::assign(p.tasks);
    p.verify();
    return p;
  }

  // External logical slots are a separate budget from physical SRAM.
  // A new traversal is considered only for a proven reusable view. Bound
  // the search to one full chunk, smaller powers of two and the old order.
  static ProjectedAttentionProgram withinBudget(I rows,I heads,I width,I stripe,I group,
                                               I bytes,bool reusable) {
    auto base=make(rows,heads,width,stripe,group);
    if(bytes<1 || base.storage.allocated>bytes)
      throw std::invalid_argument("insufficient row storage for the baseline");
    if(!reusable)return base;
    I maximum=std::min<I>(64,RowTileProblem::ceilDiv(rows,group));
    for(I wave=maximum;wave>1;) {
      auto candidate=make(rows,heads,width,stripe,group,wave);
      if(candidate.storage.allocated<=bytes)return candidate;
      I smaller=1;
      while(2*smaller<wave)smaller*=2;
      wave=smaller;
    }
    return base;
  }

  // Also applied to imported plans. Check pitch, logical head, coverage
  // and last use rather than accepting an in-bounds alias of another head.
  void verify() const {
    if(rows<=0 || rows>(I(1)<<31) || heads<1 || heads>65536 || width<1 || width>65536 ||
       stripe<=0 || group<=0 || stripe>65536 || group>65536 || (group<rows && group%stripe) ||
       heads*width>std::numeric_limits<I>::max()/2/rows)
      throw std::invalid_argument("row program geometry");
    auto check=[](bool ok){
      if(!ok)throw std::invalid_argument("inconsistent attention row program");
    };
    const I span=heads*width;
    std::array<I,5> next{};
    std::vector<I> last(tasks.size(),-1),until(storage.bytes.size(),-1);
    I allocation=0,peak=0,live=0;
    for(I bytes:storage.bytes) {
      check(bytes>0 && bytes<=std::numeric_limits<I>::max()-allocation);
      allocation+=bytes;
    }
    check(storage.allocated==allocation);
    std::vector<I> releases(tasks.size()+1,0);
    check(wave>=1 && wave<=64 && wave<=RowTileProblem::ceilDiv(rows,group));
    I head=0,step=0;
    for(I id=0;id<I(tasks.size());++id) {
      const auto &t=tasks[id];
      check(t.kind>=Query && t.kind<=Output && t.row>=0 && t.row<rows &&
            t.rows==std::min(t.kind==Context?group:stripe,rows-t.row));
      if(t.kind==Context) {
        check(t.head==head && t.row==next[Context]+step*group);
        if(++step==wave || t.row+t.rows==rows) {
          step=0;
          if(++head==heads) {head=0;next[Context]=t.row+t.rows;}
        }
      } else {
        check(t.head==-1 && t.row==next[t.kind]);
        next[t.kind]+=t.rows;
      }
      auto &a=t.lifetime;
      if(t.kind!=Output) {
        check(a.bytes==2*t.rows*(t.kind==Context?width:span) &&
              a.slot>=0 && a.slot<I(until.size()) && until[a.slot]<id &&
              storage.bytes[a.slot]==a.bytes && a.last>id && a.last<I(tasks.size()));
        until[a.slot]=a.last;
        releases[a.last+1]+=a.bytes;
      } else check(a.bytes==0 && a.slot==-1 && a.last==-1);
      live-=releases[id];
      live+=a.bytes;
      peak=std::max(peak,live);
      if(t.kind!=Context && t.kind!=Output) { check(t.links.empty());continue; }
      std::array<I,3> cursor{};
      for(auto &r:t.links) {
        check(r.producer>=0 && r.producer<id && r.columns==width);
        auto &p=tasks[r.producer];
        last[r.producer]=id;
        if(t.kind==Context) {
          check(r.operand>=0 && r.operand<=2 && p.kind==Kind(r.operand));
          I begin=r.operand==0?t.row:0;
          auto &seen=cursor[r.operand];
          check(p.row==begin+seen && r.rows==p.rows && r.from.offset==t.head*width &&
                r.from.pitch==span && r.to.pitch==width && r.to.offset==seen*width);
          seen+=r.rows;
        } else {
          check(r.operand==0 && p.kind==Context && p.head==cursor[0] &&
                p.row<=t.row && p.row+p.rows>=t.row+t.rows && r.rows==t.rows &&
                r.from.offset==(t.row-p.row)*width && r.from.pitch==width &&
                r.to.offset==p.head*width && r.to.pitch==span);
          ++cursor[0];
        }
      }
      if(t.kind==Context) check(cursor[0]==t.rows && cursor[1]==rows && cursor[2]==rows);
      else check(cursor[0]==heads);
    }
    check(peak==storage.peak && live==releases.back() &&
          std::find(until.begin(),until.end(),I{-1})==until.end());
    check(head==0 && step==0 && std::all_of(next.begin(),next.end(),[&](I i){return i==rows;}));
    for(I i=0;i<I(tasks.size());++i)check(tasks[i].lifetime.last==last[i]);
  }
};
} // namespace ftlpu::compiler::plan
