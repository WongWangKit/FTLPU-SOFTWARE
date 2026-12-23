// A standalone native core can receive immutable words at their final
// addresses. Split the compiler's C2C bindings, not the device program.
void bindDenseIngress(const Tensor &value, mlir::DictionaryAttr destination,
                      const std::string &name) {
  struct Group { mlir::DictionaryAttr home; std::map<I,V> words; };
  std::vector<Group> groups;
  const I word=s.target.memory().bytes_per_word;
  for(I index=0;index<value.size();++index) {
    auto mapped=densePhysical(destination,value.shape,index);
    auto found=std::find_if(groups.begin(),groups.end(),[&](const Group &g){return g.home==mapped.home;});
    if(found==groups.end()) {groups.push_back({mapped.home,{}});found=std::prev(groups.end());}
    auto [it,inserted]=found->words.try_emplace(mapped.index/word,V(word,-1));
    auto &lane=it->second[mapped.index%word];
    if(lane!=-1)throw std::runtime_error("attention ingress aliases logical elements");
    lane=index;
  }
  I piece=0;
  for(const auto &group:groups)for(auto it=group.words.begin();it!=group.words.end();) {
    const I first=it->first;I next=first;V indices;
    while(it!=group.words.end() && it->first==next) {
      if(llvm::is_contained(it->second,I{-1}))throw std::runtime_error("attention ingress contains an incomplete word");
      indices.insert(indices.end(),it->second.begin(),it->second.end());++it;++next;
    }
    auto tensor=view(value,indices,{1,I(indices.size())});
    auto home=s.change(group.home,J{{"base_row",field(group.home,"base_row")+first},
        {"instruction_count",next-first}});
    for(const auto &entry:live)
      if(overlap(home,entry.second) && field(home,"base_row")<field(entry.second,"base_row")+field(entry.second,"instruction_count")
          && field(entry.second,"base_row")<field(home,"base_row")+field(home,"instruction_count"))
        throw std::runtime_error("dense direct ingress "+name+" at "+text(home,"hemisphere")+
            " slice "+std::to_string(slices(home).front())+" bank "+std::to_string(field(home,"bank"))+
            " row "+std::to_string(field(home,"base_row"))+" overlaps live buffer "+
            std::to_string(entry.first.first)+"."+std::to_string(entry.first.second)+
            " row "+std::to_string(field(entry.second,"base_row")));
    const I id=inputs.size();inputs.push_back(tensor);
    s.function.insertArgument(s.function.getNumArguments(),type(&s.context,tensor),mlir::DictionaryAttr{},s.loc);
    s.binding(tensor,home,"input",id,name+".native"+std::to_string(piece++),s.function.getArgument(s.function.getNumArguments()-1));
    live[{-2,id}]=home;last[{-2,id}]=0;
  }
}
