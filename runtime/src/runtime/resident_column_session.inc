// Resolve QCTL in the same order as a regular package. Descriptors
// describe placements only. No output data or chip state is published.
void ModelSession::verify_resident_placement(ResidentDescriptors& preview) {
  if (!loaded_ || package_.invocations.size()!=1 || !resident_columns_.empty() ||
      (resident_imports_.empty() && resident_exports_.empty() && retained_inputs_.empty()))
    throw std::invalid_argument("expected a single linked column program");
  const auto& invocation=package_.invocations.front();
  const auto& plan=memory_plan_.invocations.front();
  auto input=materialize_model_executable(package_.executables.at(invocation.executable_index));
  if(input.queue_control_protocol)input=macro_queue_link_input(input);
  const auto program=parameterize_program(package_,invocation,plan,std::move(input));
  auto uploads=check_resident_columns(program,plan,preview);
  preview.merge(uploads);
  if(!uploads.empty())throw std::logic_error("duplicate resident input");
  for(const auto& [name,ref]:resident_imports_)
    if(ref.last)preview.erase(ref.id);
  for(const auto& out:plan.outputs) {
    auto e=resident_exports_.find(out.value);
    if (e==resident_exports_.end())continue;
    auto value=ResidentMatrix::decode(find_binding(program,BindingAccess::Output,out.binding_index),
                                      program.hardware);
    if(!preview.emplace(e->second,ResidentExport{program.target_abi,std::move(value)}).second)
      throw std::logic_error("duplicate resident export");
  }
}

// Drained, immutable, single-program column interfaces. The compiler
// has bound all addresses. Runtime only verifies those bindings.
// Never infer retention from a coincidentally equal address.
void ModelSession::retain_resident_output(const std::string& value, const std::string& id) {
  const auto *metadata=find_value_metadata(value);
  if (!loaded_ || completed_invocation_ || !metadata || !metadata->external_output ||
      id.empty() || !c2c_system_ || package_.invocations.size()!=1 ||
      !memory_plan_.resident_tensors.empty() || !package_.states.empty() ||
      resident_columns_.contains(id) || ddr_outputs_.contains(value) ||
      !resident_exports_.emplace(value,id).second)
    throw std::invalid_argument("invalid resident export "+value);
}

void ModelSession::bind_resident_columns(const std::string& value, const std::string& id,
                                         std::size_t row, std::size_t column, bool last) {
  const auto *metadata=find_value_metadata(value);
  if (!loaded_ || completed_invocation_ || !metadata || !metadata->external_input ||
      id.empty() || ddr_inputs_.contains(value) ||
      host_input_overrides_.contains(value) ||
      !resident_imports_.emplace(value,ResidentImport{id,row,column,last}).second)
    throw std::invalid_argument("invalid resident import "+value);
}

void ModelSession::retain_resident_input(const std::string& value, const std::string& id,
                                         unsigned mask) {
  const auto *metadata=find_value_metadata(value);
  if (!loaded_ || completed_invocation_ || !metadata || !metadata->external_input ||
      !mask || mask>3 || id.empty() || !c2c_system_ || package_.invocations.size()!=1 ||
      resident_columns_.contains(id) || resident_imports_.contains(value) ||
      !host_input_overrides_.contains(value) ||
      !retained_inputs_.emplace(value,RetainedInput{id,mask}).second)
    throw std::invalid_argument("invalid retained input "+value);
}

ModelSession::ResidentDescriptors ModelSession::check_resident_columns(const BinaryProgram& program,
                                         const SessionInvocationPlan& plan,
                                         const ResidentDescriptors& liveValues) {
  if (liveValues.empty() && resident_exports_.empty() && resident_imports_.empty() &&
      retained_inputs_.empty()) return {};
  if (!c2c_system_ || !runtime_.can_load_program() || !program.native_blocks.empty() ||
      !program.routing_descriptors.empty() || !plan.states.empty() || completed_invocation_ ||
      package_.invocations.size()!=1 || !memory_plan_.resident_tensors.empty() ||
      !prefetched_inputs_.empty() || !table_inputs_.empty() || !indexed_weights_.empty() ||
      !ddr_inputs_.empty() || !ddr_outputs_.empty() || !moe_operands_.empty() ||
      std::getenv("FTLPU_SESSION_STOP_CYCLE") || std::getenv("FTLPU_SESSION_EXECUTE_LINKED_IMAGE"))
    throw std::logic_error("resident columns require a drained, stateless native invocation");
  const auto &hw=program.hardware;
  const auto qid=[](auto side,auto slice,auto bank) {
    return InstructionControlUnit::mem_queue(static_cast<Hemisphere>(side),slice,bank);
  };
  using Rows=std::map<std::size_t,std::set<std::int64_t>>;
  Rows live,retained,produced;
  auto track=[&](Rows& dst,const ResidentMatrix& m) {
    for (const auto& word:m.words) for(unsigned side=0;side<2;++side)
      if(word.mask&(1u<<side))for(auto slice:word.planes)
        if(!dst[qid(side,slice,word.bank)].insert(word.row).second)
          throw std::logic_error("aliased resident column addresses");
  };
  std::map<std::string,bool> release;
  std::size_t matched=0;
  for (const auto &in:plan.inputs) {
    const auto e=resident_imports_.find(in.value);
    if (e==resident_imports_.end()) continue;
    const auto &ref=e->second;
    if (!liveValues.contains(ref.id)) throw std::invalid_argument("missing resident producer "+ref.id);
    const auto &src=liveValues.at(ref.id);
    const auto &binding=find_binding(program,BindingAccess::Input,in.binding_index);
    if (in.transfer!=SessionTransferKind::HostUpload || host_input_overrides_.contains(in.value) ||
        src.abi!=program.target_abi || binding.paged_weight || binding.role=="prefetch.input" ||
        (release.count(ref.id) && release.at(ref.id)!=ref.last))
      throw std::invalid_argument("invalid resident input policy "+in.value);
    release[ref.id]=ref.last;
    const auto target=ResidentMatrix::decode(binding,hw);
    const auto &from=src.value;
    if (target.type!=from.type || target.width!=from.width ||
        ref.first>=std::size_t(from.columns) || ref.first%from.width ||
        ref.row>=std::size_t(from.rows) || target.rows>from.rows-std::int64_t(ref.row) ||
        target.columns>from.columns+from.width-1-std::int64_t(ref.first))
      throw std::invalid_argument("invalid resident column extent "+in.value);
    for (std::int64_t r=0;r<target.rows;++r)for(std::int64_t col=0;col<target.columns;col+=target.width) {
      const auto& read=target.at(r,col);
      auto expected=from.at(ref.row+r,ref.first+col);
      if ((expected.mask&read.mask)!=read.mask)
        throw std::invalid_argument("resident input selects absent hemisphere "+in.value);
      expected.mask=read.mask;
      if (expected!=read)
        throw std::invalid_argument("resident input address mismatch "+in.value);
    }
    ++matched;
  }
  if (matched!=resident_imports_.size())throw std::invalid_argument("missing resident input");
  for (const auto &[id,state]:liveValues) {
    if (state.abi!=program.target_abi)throw std::logic_error("resident column crossed target ABI");
    track(live,state.value);
    if(!release[id])track(retained,state.value);
  }
  for (const auto &entry:plan.outputs)
    if(resident_exports_.contains(entry.value))
      track(produced,ResidentMatrix::decode(find_binding(program,BindingAccess::Output,entry.binding_index),hw));
  if(!resident_exports_.empty() && (produced.empty() || resident_exports_.size()!=1))
    throw std::invalid_argument("unresolved resident export");

  // A retained upload must be populated by its own C2C segments and
  // must survive the producer's complete MEM program intact.
  ResidentDescriptors uploads;
  Rows forwarded;
  for (const auto& in:plan.inputs) {
    auto it=retained_inputs_.find(in.value);
    if(it==retained_inputs_.end())continue;
    const auto& [id,mask]=it->second;
    const auto& b=find_binding(program,BindingAccess::Input,in.binding_index);
    if(b.paged_weight || b.role=="prefetch.input" || in.transfer!=SessionTransferKind::HostUpload ||
       !host_input_overrides_.contains(in.value) || resident_imports_.contains(in.value) ||
       liveValues.contains(id) || !program.weight_page_uses.empty() ||
       std::any_of(resident_exports_.begin(),resident_exports_.end(),[&](auto& kv){return kv.second==id;}))
      throw std::invalid_argument("invalid retained input policy "+in.value);
    auto m=ResidentMatrix::decode(b,hw);
    for(auto& word:m.words) {
      if((word.mask&mask)!=mask)throw std::invalid_argument("cannot retain absent input hemisphere");
      word.mask=mask;
    }
    track(retained,m);
    track(forwarded,m);
    if(!uploads.emplace(id,ResidentExport{program.target_abi,std::move(m)}).second)
      throw std::logic_error("duplicate retained input id");
  }
  if(uploads.size()!=retained_inputs_.size())throw std::invalid_argument("missing retained input");
  auto overlap=[](const Rows& use, std::size_t queue, auto first, auto count) {
    const auto found=use.find(queue);
    if(found==use.end())return false;
    const auto row=found->second.lower_bound(first);
    return row!=found->second.end() && *row<std::int64_t(first)+count;
  };
  // No page or unrelated upload may target a retained row. Check
  // complete page segments across both banks, independent of timing.
  for(const auto &in:plan.inputs) {
    if((live.empty() && forwarded.empty()) || resident_imports_.contains(in.value))continue;
    const auto &b=find_binding(program,BindingAccess::Input,in.binding_index);
    if (b.paged_weight && in.transfer==SessionTransferKind::WeightPage) {
      const auto &slices=b.page_storage_slices.empty()?b.slices:b.page_storage_slices;
      bool shared=false;
      for (auto slice:slices)for(unsigned side=0;side<2;++side)
        for (unsigned bank=0;bank<hw.banks_per_slice;++bank)
          shared|=live.contains(qid(side,slice,bank));
      if(!shared)continue;
      bool seen=false;
      for(const auto& use:program.weight_page_uses)if(use.binding_index==in.binding_index) {
        const auto page=pack_weight_binding_page(b,use.page_index,resolve_value(in.value),hw);
        if(page.segments.empty() || use.bank>=hw.banks_per_slice)
          throw std::invalid_argument("invalid shared page descriptor");
        for(const auto& s:page.segments)
          if(overlap(live,qid(s.hemisphere,s.slice,use.bank),s.base_row,s.vector_count))
            throw std::invalid_argument("dynamic page overlaps resident queues");
        seen=true;
      }
      if(!seen)throw std::invalid_argument("missing shared page placement");
      continue;
    }
    if(in.transfer!=SessionTransferKind::HostUpload || b.paged_weight || b.role=="prefetch.input")
      throw std::invalid_argument("unsupported load with live resident columns");
    const auto image=pack_binding_image(b,resolve_value(in.value),hw);
    Rows own;
    if(auto e=retained_inputs_.find(in.value);e!=retained_inputs_.end())
      track(own,uploads.at(e->second.id).value);
    for(const auto& s:image.segments) {
      const auto queue=qid(s.hemisphere,s.slice,b.bank);
      if(overlap(live,queue,s.base_row,s.vector_count))
        throw std::logic_error("input overwrites a resident column "+in.value);
      if(!overlap(forwarded,queue,s.base_row,s.vector_count))continue;
      for(std::int64_t r=s.base_row;r<std::int64_t(s.base_row)+s.vector_count;++r)
        if(forwarded.at(queue).count(r) && !own[queue].erase(r))
          throw std::logic_error("input overwrites a retained upload "+in.value);
    }
    for(const auto& [queue,rows]:own)if(!rows.empty())
      throw std::logic_error("retained input is missing a C2C row");
  }
  // Last consumers inherit the compiler's original input lifetime.
  // For values live beyond this launch also prove absence of all MEM
  // writes, including scratch. Expand only the relevant physical queues.
  // Outputs must have actual producers on every declared side.
  const auto stripped=without_compiled_mem_read_sync(without_compiled_mem_write_sync(program));
  for (const auto &q:stripped.queues) {
    if (q.kind!=QueueKind::Mem || (!retained.contains(q.index) && !produced.contains(q.index)))continue;
    const auto write=[&](std::int64_t row) {
      if (row<0 || row>=hw.sram_depth_rows)throw std::logic_error("resident write outside SRAM");
      if (auto i=retained.find(q.index);i!=retained.end() && i->second.count(row))
        throw std::logic_error("resident column overwritten on queue "+std::to_string(q.index)+
                               " row "+std::to_string(row));
      if (auto it=produced.find(q.index);it!=produced.end())it->second.erase(row);
    };
    const auto mem=[](const QueueCommand& cmd) {
      if(cmd.instruction_kind!=InstructionKind::Mem)
        throw std::logic_error("invalid resident MEM instruction");
      const auto op=isa::decode_mem_instruction(std::uint64_t(cmd.words[0])|
                                               (std::uint64_t(cmd.words[1])<<32));
      if (op.opcode!=MemOpcode::Read && op.opcode!=MemOpcode::Write && op.opcode!=MemOpcode::Gather)
        throw std::logic_error("unsupported resident MEM addressing");
      return op;
    };
    if(std::ranges::all_of(q.commands,is_macro_schedule_command)) {
      std::size_t left=16u*1024*1024;
      if(!inspect_mem_macro_runs(stripped,q,left))throw std::logic_error("resident macro inspection");
      for (const auto& cmd:q.commands) {
        const auto op=mem(cmd);
        if(op.opcode!=MemOpcode::Write)continue;
        const auto m=decode_macro_schedule_command(cmd);
        if(m.inner_count>left/m.outer_count || ((m.inner_stride || m.outer_stride) &&
              m.induction_target!=IcuInductionTarget::MemAddress))
          throw std::invalid_argument("invalid resident write induction");
        left-=m.inner_count*m.outer_count;
        for(std::int64_t i=0;i<std::int64_t(m.outer_count);++i)
          for(std::int64_t j=0;j<std::int64_t(m.inner_count);++j)
            write(std::int64_t(op.address)+i*m.outer_stride+j*m.inner_stride);
      }
    } else {
      BinaryProgram one;
      one.hardware=program.hardware;
      one.max_cycle=program.max_cycle;
      one.queues.push_back(q);
      const auto result=inspect_logical_issues(one,1024u*1024);
      for(const auto &issue:result.queues.at(0).issues) {
        const auto op=mem(issue.instruction);
        if(op.opcode==MemOpcode::Write)write(op.address);
      }
    }
  }
  for(const auto &[index,rows]:produced) if(!rows.empty())
    throw std::logic_error("unwritten resident output on queue "+std::to_string(index)+
                           " row "+std::to_string(*rows.begin()));
  return uploads;
}
