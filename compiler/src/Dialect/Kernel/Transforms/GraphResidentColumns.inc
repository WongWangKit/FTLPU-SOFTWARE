// Optional physical interface for a closed vector island. Logical tiling
// belongs to Plan. Here the adjacent executable supplies *constraints*
// on the same allocator and port checks as standalone Tensor binding.
// Paths are read only while binding. No path or peer graph is required
// to replay the resulting Stream.
struct ResidentPin {
  V slices;
  I bank,row,rows;
  std::string side;
};
std::map<Key,ResidentPin> residentPins;
std::map<Key,ResidentPin> residentInputs; // logical argument and linear origin
std::set<Key> consumedResidentInputs;
std::set<I> retainedInputs;
std::map<I,I> repeatedInputs;
std::set<I> consumedRepeats;

void bindResidentInterface(const fs::path &file) {
  namespace rt=ftlpu::software::runtime;
  if(!planner.columnAffine || finals.size()!=1 || finals.front().shape.size()!=2 ||
      finals.front().dtype!="bf16" || externalOutputs.size()!=1)
    throw std::runtime_error("resident columns require one closed affine result");
  const auto &result=finals.front();
  const I word=s.target.memory().bytes_per_word;
  const auto rows=result.shape[0],width=result.shape[1];
  if(rows<=0 || width<=0 || (planner.splitAffineRows && rows%4))
    throw std::runtime_error("invalid resident matrix dimensions");
  const I slicesPerSide=s.target.memory().slices_per_hemisphere;
  const I depth=s.target.memory().words_per_bank;
  auto parse=[](const fs::path &path) -> J {
    auto doc=llvm::json::parse(read(path));
    if(!doc)throw std::runtime_error("invalid resident interface JSON: "+llvm::toString(doc.takeError()));
    if(!doc->getAsObject())throw std::runtime_error("expected resident interface object");
    return std::move(*doc->getAsObject());
  };
  auto edge=parse(file);
  for(const auto &attr:edge)
    if(attr.first!="destination" && attr.first!="preserve_across" &&
       attr.first!="sources" && attr.first!="broadcast")
      throw std::runtime_error("unknown resident interface field");
  auto pathOf=[&](const J &o) -> fs::path {
    auto name=o.getString("directory");
    if(!name || name->empty())throw std::runtime_error("missing resident peer directory");
    return file.parent_path()/name->str();
  };
  auto requireNumber=[](const J &obj,llvm::StringRef key) -> I {
    auto n=obj.getInteger(key);
    if(!n || *n<0)throw std::runtime_error("invalid resident field: "+key.str());
    return *n;
  };
  auto array=[](const J &obj,llvm::StringRef key) -> const llvm::json::Array& {
    auto a=obj.getArray(key);
    if(!a)throw std::runtime_error("missing resident array: "+key.str());
    return *a;
  };
  auto getPin=[&](const rt::ResidentWord &w,I length)->ResidentPin {
    return {V(w.planes.begin(),w.planes.end()),w.bank,w.row,length,
            w.mask==1?"east":w.mask==2?"west":"both"};
  };
  auto image=[&](const fs::path &dir) {
    auto p=rt::read_binary_program(dir/"task0.ftlpu");
    if(p.hardware.bytes_per_word!=word || p.hardware.slices_per_hemisphere!=slicesPerSide ||
       p.hardware.banks_per_slice!=s.target.memory().banks_per_slice ||
       p.hardware.sram_depth_rows!=depth || !p.native_blocks.empty())
      throw std::runtime_error("resident peer has incompatible MEM geometry");
    return p;
  };
  if(edge.get("broadcast"))for(auto &v:array(edge,"broadcast")) {
    const auto *spec=v.getAsObject();
    if(!spec)throw std::runtime_error("invalid broadcast descriptor");
    I argument=requireNumber(*spec,"argument"),repeat=requireNumber(*spec,"repeat");
    if(repeat<=1 || rows%repeat || !repeatedInputs.emplace(argument,repeat).second)
      throw std::runtime_error("invalid broadcast repetition");
  }
  if(edge.get("sources"))for(auto &v:array(edge,"sources")) {
    auto spec=v.getAsObject();
    if(!spec)throw std::runtime_error("invalid resident input");
    const I argument=requireNumber(*spec,"argument");
    if(repeatedInputs.count(argument))throw std::runtime_error("resident source cannot be broadcast");
    auto p=image(pathOf(*spec));
    const rt::BinaryBinding *src=nullptr;
    for(const auto &b:p.bindings)if(b.access==rt::BindingAccess::Output) {
      if(src || b.index)throw std::runtime_error("ambiguous resident output");
      src=&b;
    }
    if(!src)throw std::runtime_error("missing resident output");
    auto matrix=rt::ResidentMatrix::decode(*src,p.hardware);
    if(matrix.rows!=rows || matrix.columns!=width || !retainedInputs.insert(argument).second)
      throw std::runtime_error("resident matrix shape or argument mismatch");
    const I chunk=planner.splitAffineRows?rows/4:rows;
    for(I r=0;r<rows;r+=chunk)for(I c=0;c<width;c+=word) {
      auto base=matrix.at(r,c);
      for(I j=0;j<chunk;++j) {
        auto current=base;current.row+=j;
        if(current!=matrix.at(r+j,c))
          throw std::runtime_error("resident source requires a finer row tile");
      }
      residentInputs.emplace(Key{argument,r*width+c},getPin(base,chunk));
    }
  }
  // Resolve the destination or a free interval valid over another
  // executable. The latter is for a skip edge with a second reader.
  const auto pinResult=[&](I c,ResidentPin home) {
    const auto ref=result.refs.at(c);
    const auto &writer=planner.nodes.at(ref.node);
    if(ref.index || ref.output || !writer.function ||
        !writer.function->hasAttr("ftlpu.column_affine") ||
        writer.outputs.size()!=1 || writer.outputs[0].shape!=V{rows,word} ||
        home.slices.size()!=2 || home.side!="both" ||
        !residentPins.emplace(Key{ref.node,ref.output},home).second)
      throw std::runtime_error("unsupported resident column producer");
    for(I r=0;r<rows;++r)for(I k=0;k<std::min(word,width-c);++k) {
      const auto &piece=result.refs.at(r*width+c+k);
      if(piece.node!=ref.node || piece.output!=ref.output || piece.index!=r*word+k)
        throw std::runtime_error("non-identity resident output view");
    }
  };
  if(edge.get("destination")) {
    const auto *dst=edge.getObject("destination");
    if(!dst || edge.get("preserve_across"))throw std::runtime_error("ambiguous resident destination");
    const auto dir=pathOf(*dst);
    auto p=image(dir);
    const auto graph=parse(dir/"graph_plan.json");
    const I arg=requireNumber(*dst,"argument");
    for(auto &v:array(graph,"input_sources")) {
      auto input=v.getAsObject();
      if(!input || input->getInteger("logical_argument")!=arg)continue;
      I index=requireNumber(*input,"binding_index");
      auto c=requireNumber(*input,"source_offset");
      auto it=std::find_if(p.bindings.begin(),p.bindings.end(),[&](const auto &b) {
        return b.access==rt::BindingAccess::Input && b.index==index;
      });
      if(it==p.bindings.end() || c%word || c>=width)
        throw std::runtime_error("invalid resident input origin");
      auto matrix=rt::ResidentMatrix::decode(*it,p.hardware);
      if(matrix.rows!=rows || matrix.columns%word ||
          matrix.columns>width+word-1-c || matrix.type!=rt::BindingElementType::BF16)
        throw std::runtime_error("incompatible resident consumer");
      for(I j=0;j<matrix.columns;j+=word) {
        auto base=matrix.at(0,j);
        for(I r=0;r<rows;++r) {
          auto current=base;current.row+=r;
          if(current!=matrix.at(r,j))throw std::runtime_error("nonlinear resident consumer");
        }
        pinResult(c+j,getPin(base,rows));
      }
    }
  } else if(edge.get("preserve_across")) {
    auto next=edge.getObject("preserve_across");
    if(!next)throw std::runtime_error("invalid skip interval");
    const auto dir=pathOf(*next);
    (void)image(dir);
    const auto graph=parse(dir/"graph_plan.json");
    // Protect both hemispheres, all declared live ranges, upload
    // reservations and the complete set of dynamic weight queues.
    const auto banks=s.target.memory().banks_per_slice;
    using Interval=std::pair<I,I>;
    std::map<Key,std::vector<Interval>> occupied;
    for(auto &v:array(graph,"weight_slot_slices")) {
      auto id=v.getAsInteger();
      if(!id)throw std::runtime_error("bad weight slot");
      for(I b=0;b<banks;++b)occupied[{b,*id}].push_back({0,depth});
    }
    for(auto &v:array(graph,"memory_resource_allocations")) {
      auto a=v.getAsObject();
      if(!a)throw std::runtime_error("unidentified live interval");
      I begin=requireNumber(*a,"base_row"),count=requireNumber(*a,"rows");
      if(begin>=depth || count>depth-begin)throw std::runtime_error("invalid resident interval");
      for(auto &bv:array(*a,"banks"))for(auto &sv:array(*a,"slices")) {
        auto b=bv.getAsInteger(),id=sv.getAsInteger();
        if(!b || !id)throw std::runtime_error("invalid resident reservation");
        occupied[{*b,*id}].push_back({begin,begin+count});
      }
    }
    // Use one bank for the persistent result. Concentrating it in
    // the fewest free slice pairs leaves more independent vector ports.
    I c=0;
    for(I b=0;b<banks && !c;++b) {
      std::vector<ResidentPin> choices;
      for(I first=0;first+2<=slicesPerSide;first+=2) {
        // A retained value is written while its multiplicand is
        // consumed. Different addresses on that queue do not suffice.
        if(columnQueueOccupied(b,first,2))continue;
        std::vector<Interval> spans;
        for(I id:{first,first+1}) {
          auto &taken=occupied[{b,id}];
          spans.insert(spans.end(),taken.begin(),taken.end());
        }
        std::sort(spans.begin(),spans.end());
        spans.emplace_back(depth,depth);
        I pos=0;
        for(auto [begin,end]:spans) {
          while(pos+rows<=begin) {
            choices.push_back({{first,first+1},b,pos,rows,"both"});
            pos+=rows;
          }
          pos=std::max(pos,end);
        }
      }
      if(I(choices.size())*word<width)continue;
      for(auto &home:choices) {
        pinResult(c,home);
        c+=word;
        if(c>=width)break;
      }
    }
  }
  if((edge.get("destination") || edge.get("preserve_across")) &&
     I(residentPins.size())!=(width+word-1)/word)
    throw std::runtime_error("resident destination does not cover the logical matrix");
}

const ResidentPin* columnHome(Key key) const {
  auto it=residentPins.find(key);
  return it==residentPins.end()?nullptr:&it->second;
}
bool columnQueueOccupied(I bank,I first,I planes) const {
  auto conflicts=[&](const auto &entry) {
    const auto &p=entry.second;
    return bank==p.bank && first+planes>p.slices.front() && first<=p.slices.back();
  };
  return llvm::any_of(residentInputs,conflicts) || llvm::any_of(residentPins,conflicts);
}
