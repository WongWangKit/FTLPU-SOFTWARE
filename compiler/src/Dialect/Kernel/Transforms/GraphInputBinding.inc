// Linker methods for the physical binding stage.
  I externalLastUse(const Tensor &value, I fallback) const {
    // Imported constant/view identity describes the external SSA storage.
    // Determine its complete residency before the first C2C home is chosen,
    // including consumers reached through a virtual graph input/join.
    const auto aliases = [&](const Tensor &candidate) {
      if (!candidate.external() || candidate.dtype != value.dtype) return false;
      if (candidate.constant != value.constant)
        return !planner.isArgument(candidate) && !planner.isArgument(value)
            && candidate.shape == value.shape && candidate.data == value.data;
      return !candidate.sourceContiguous || !value.sourceContiguous ||
          (candidate.sourceOffset < value.sourceOffset + value.size() &&
           value.sourceOffset < candidate.sourceOffset + candidate.size());
    };
    I end = fallback;
    for (I ni = 0; ni < I(planner.nodes.size()); ++ni) {
      const auto &node = planner.nodes[ni];
      if (!llvm::any_of(node.inputs, aliases)) continue;
      end = std::max(end, ni);
      if (!node.module)
        for (I oi = 0; oi < I(node.outputs.size()); ++oi)
          if (auto use = last.find({ni, oi}); use != last.end())
            end = std::max(end, use->second);
    }
    if (llvm::any_of(finals, aliases)) end = planner.nodes.size();
    // A linked entry may read the operand after this call returns.
    if (planner.panelHoldInputs && planner.isArgument(value) &&
        value.dtype=="bf16" && (value.constant==1 || value.constant==2))
      end = planner.nodes.size();
    return end;
  }
  Static input(const Tensor &t, mlir::DictionaryAttr original,
               std::string name, bool directNativeIngress = false,
               I directLastUse = 0,
               const std::vector<mlir::DictionaryAttr> &forbiddenQueues = {},
               bool resolveOverlapNative = false, bool mirroredBinding = false,
               bool fixedSourceBinding = false, bool nativeBroadcast = false,
               llvm::ArrayRef<I> concurrentReadSlices = {}, bool preferInwardTap = false,
               std::optional<Key> waveSource = {}) {
    directLastUse = externalLastUse(t, directLastUse);
    if(std::getenv("FTLPU_GRAPH_PROGRESS"))llvm::errs()<<"graph: binding "<<name<<" bytes="<<t.data.size()<<"\n";
    // A later independent projection may already have an immutable C2C home
    // from QKV. Reuse it when its physical queues satisfy the joint plan;
    // isolating execution queues must not imply uploading the tensor twice.
    if(resolveOverlapNative)
      for(const auto& entry:statics) {
        const auto& parent=inputs[entry.second.index];
        const auto home=entry.second.p;
        const auto kind=text(home,"kind"),requested=text(original,"kind");
        const bool compatible=kind=="fp16_pair_planar" && slices(home).size()==2
            && !home.get("storage_shape")
            && field(home,"instruction_count")==field(original,"instruction_count")
            && ((requested=="fp16_pair_planar" && slices(original).size()==2)
                || requested=="fp16_mxm_activation_planar");
        const bool sameSource = planner.isArgument(t) || planner.isArgument(parent)
            ? parent.constant == t.constant && parent.sourceContiguous == t.sourceContiguous
                && parent.sourceOffset == t.sourceOffset && parent.sourceView == t.sourceView
            : parent.data == t.data;
        if(!compatible || parent.dtype!=t.dtype || parent.shape!=t.shape || !sameSource
            || text(home,"hemisphere")!=text(original,"hemisphere")
            || llvm::any_of(forbiddenQueues,[&](auto p){return overlap(home,p);}))continue;
        last[{-2,entry.second.index}]=std::max(last[{-2,entry.second.index}],directLastUse);
        return entry.second;
      }
    // Views of a retained activation use the original upload and carry
    // their logical offset into the on-chip layout conversion.
    if (t.external() && t.sourceContiguous && !fixedSourceBinding && !mirroredBinding && (!resolveOverlapNative || forbiddenQueues.empty()))
      for (const auto &entry : statics) {
        const auto &parent = inputs[entry.second.index];
        if (((planner.isArgument(parent) || planner.isArgument(t)) && parent.constant != t.constant)
            || !parent.sourceContiguous ||
            parent.dtype != t.dtype || parent.size() < t.size() ||
            (parent.shape == t.shape && parent.sourceOffset == t.sourceOffset) ||
            text(entry.second.p,"kind") != "fp16_mxm_distributed_16") continue;
        const I offset = t.sourceOffset-parent.sourceOffset;
        if (offset<0 || offset+t.size()>parent.size() ||
            !std::equal(t.data.begin(),t.data.end(),parent.data.begin()+offset*t.bytes())) continue;
        auto alias = entry.second;
        alias.p = s.change(alias.p,J{{"storage_shape",s.array(parent.shape)},
                                    {"storage_offset",offset}});
        return alias;
      }
    // Equal immutable values can share a reservation across hemispheres;
    // move() routes them to the consumer's final placement. A side change
    // during memory planning must not allocate a new initially uploaded
    // binding in storage already used by an earlier producer.
    // Two independently supplied arguments can contain identical fixture
    // bytes. Only the SSA source and proven view describe reusable storage.
    std::string identity;
    if (planner.isArgument(t)) {
      identity = "argument:" + std::to_string(t.constant) + ":" + std::to_string(t.sourceOffset) + ":";
      identity += t.sourceView;
    } else {
      identity = "literal:";
      identity.append(reinterpret_cast<const char *>(t.data.data()), t.data.size());
    }
    identity += t.dtype;
    for (I d : t.shape)
      identity += "," + std::to_string(d);
    // The same expanded head gain can feed disjoint vector frames. Its
    // first upload already reserved the full SSA lifetime. Reuse only a
    // matching view with a live, queue-compatible four-plane home.
    if (planner.residentHeadRotary && planner.shareStripeGains &&
        !forbiddenQueues.empty() && !directNativeIngress && !mirroredBinding &&
        !fixedSourceBinding && !resolveOverlapNative && planner.isArgument(t) &&
        t.dtype=="f32" && !t.sourceContiguous && !t.sourceView.empty() &&
        text(original,"kind")=="fp32_quad_planar" &&
        text(original,"hemisphere")=="both" && !original.get("storage_shape") &&
        !original.get("planar_read") && t.shape.size()==2 &&
        t.shape[1]==s.target.memory().bytes_per_word &&
        field(original,"instruction_count")==t.shape[0]) {
      for (const auto &[_,binding] : statics) {
        const auto &parent=inputs[binding.index];
        auto home=binding.p;
        auto end=last.find({-2,binding.index});
        if (parent.constant!=t.constant || parent.sourceContiguous ||
            parent.sourceOffset!=t.sourceOffset || parent.shape!=t.shape ||
            parent.dtype!=t.dtype || parent.sourceView!=t.sourceView ||
            end==last.end() || end->second<directLastUse ||
            text(home,"kind")!="fp32_quad_planar" || text(home,"hemisphere")!="both" ||
            slices(home).size()!=4 || field(home,"instruction_count")!=t.shape[0] ||
            field(home,"address_stride",1)!=1 || home.get("storage_shape") ||
            home.get("planar_read") || home.get("native_read_home") ||
            llvm::any_of(forbiddenQueues,[&](auto q){return overlap(q,home);}))continue;
        return binding;
      }
    }
    if(!forbiddenQueues.empty()) identity += ":isolated:" + name;
    // A mirrored contraction home must not alias a same-valued single-side
    // upload: both physical fabrics will read their own matrix rows.
    if(mirroredBinding)identity += ":mirrored";
    // These are separate request argument subranges, even when an example
    // packet happens to contain identical bytes in two of them.
    if(fixedSourceBinding)identity += ":argument_range:" + name;
    // A reused external activation has one physical lifetime, even when its
    // consumers request different layouts. Keep a distributed on-chip home
    // and materialize each consumer layout from that shared binding.
    I activationLastUse = directLastUse;
    bool sharedActivation = false;
    mlir::DictionaryAttr activationPrototype;
    if (t.dtype == "bf16" && t.shape.size() == 2 && t.shape[0] > 1) {
      I consumers = 0;
      for (I ni=0; ni<I(planner.nodes.size()); ++ni)
        for (I ai=0; ai<I(planner.nodes[ni].inputs.size()); ++ai) {
          const auto &candidate = planner.nodes[ni].inputs[ai];
          if (candidate.external() && candidate.dtype == t.dtype &&
              (candidate.constant == t.constant || (!planner.isArgument(candidate) && !planner.isArgument(t))) &&
              candidate.sourceContiguous && t.sourceContiguous &&
              candidate.sourceOffset >= t.sourceOffset &&
              candidate.sourceOffset-t.sourceOffset+candidate.size() <= t.size() &&
              std::equal(candidate.data.begin(),candidate.data.end(),
                  t.data.begin()+(candidate.sourceOffset-t.sourceOffset)*t.bytes())) {
            ++consumers;
            activationLastUse = std::max(activationLastUse, ni);
            if (ai >= I(planner.nodes[ni].in.size())) continue;
            auto placement = planner.nodes[ni].in[ai];
            if (candidate.shape == t.shape &&
                text(placement,"kind") == "fp16_mxm_distributed_16")
              activationPrototype = placement;
          }
        }
      sharedActivation = consumers > 1 && bool(activationPrototype);
    }
    identity += sharedActivation ? "shared_activation" : text(original, "kind");
    // Equal weights in different paged kernels are distinct residency
    // intervals. A later head batch must reload its KV page after intervening
    // Q/O pages have reused that physical bank.
    if (original.get("page_last_consumer_node"))
      identity += ":projection_page:" + std::to_string(field(original,"page_consumer_node"));
    else if ((original.getAs<mlir::BoolAttr>("paged_weight") && original.getAs<mlir::BoolAttr>("paged_weight").getValue())
        || (t.byteWeight() && text(original,"kind")=="w8a16_mxm_weight_striped"))
      identity += ":" + name;
    if (!sharedActivation && !scalar(original)) {
      for (I x : slices(original))
        identity += "," + std::to_string(x);
    }
    if (auto it = statics.find(identity); it != statics.end()) {
      auto use = last.find({-2, it->second.index});
      if (use != last.end()) use->second = std::max(use->second, directLastUse);
      return it->second;
    }
    auto p = original;
    I index = inputs.size();
    if (retainedInputs.count(t.constant)) {
      const Key origin{t.constant,t.sourceOffset};
      auto it=residentInputs.find(origin);
      if(it==residentInputs.end() || t.shape!=V{it->second.rows,s.target.memory().bytes_per_word} ||
         t.bytes()!=I(it->second.slices.size()) || !consumedResidentInputs.insert(origin).second ||
         !residentPins.emplace(Key{-2,index},it->second).second)
        throw GraphSramAllocationFailure("incompatible resident source: "+name);
      last[{-2,index}]=I(planner.nodes.size());
      p=allocate({-2,index},t,it->second.side,1,{},forbiddenQueues);
    } else if (sharedActivation) {
      last[{-2,index}] = activationLastUse;
      auto prototype = s.change(activationPrototype,J{{"hemisphere","east"},
          {"bank",1},{"base_row",0}});
      p = allocate({-2,index},t,"east",1,prototype);
    } else if (directNativeIngress) {
      // The first RMSNorm is the initial consumer of these external values.
      // C2C can pack its distributed activation and broadcast gamma directly
      // into the native placements; a generic two-plane staging binding would
      // immediately require a MEM -> VXM -> MEM layout conversion.
      last[{-2, index}] = directLastUse;
      if (text(p,"kind") == "fp16_pair_planar" || text(p,"kind") == "fp32_quad_planar") {
        // Direct ingress still owns SRAM until the external SSA value's last
        // consumer. Its first norm's preferred home may be reused by native
        // private tables much later, so apply the same lifetime allocator as
        // retained graph results and bind the selected home before emission.
        p = allocate({-2,index},t,text(p,"hemisphere"),1,p,forbiddenQueues,{},concurrentReadSlices);
      } else {
      if(weightPingPong && field(p,"base_row")<weightPolicy.base_row+weightPolicy.rows
          && weightPolicy.base_row<field(p,"base_row")+field(p,"instruction_count")
          && llvm::any_of(slices(p),[&](I slice){return weightSlotSlices.count(slice)!=0;}))
        throw std::runtime_error("direct native ingress overlaps reserved weight capacity: "+name);
      for (const auto &entry : live)
        if (overlap(p, entry.second))
          throw std::runtime_error("direct native input overlaps a live binding: " + name);
      live[{-2, index}] = p;
      }
    } else if (auto paged = p.getAs<mlir::BoolAttr>("paged_weight"); paged && paged.getValue()) {
      // Native composite operators already own their physical page layout.
      // Preserve it and let compiler page SYNCs and runtime C2C feed the data.
    } else if (t.byteWeight() && text(p, "kind") == "w8a16_mxm_weight_striped") {
      p = s.change(p, J{{"bank", weightPingPong ? field(p,"bank") : 0},
                        {"base_row", weightPingPong ? field(p,"base_row") : 0},
                        {"paged_weight", true},
                        {"page_count", 1},
                        {"page_rows", field(p, "instruction_count")},
                        {"page_granularity", t.shape[1] / (s.target.memory().hemispheres*s.target.throughput().mxm_rows)},
                        {"page_role_group_base", 0},
                        {"page_role_group_count", 1},
                        {"page_items_per_slice_group", t.shape[1] / (s.target.memory().hemispheres*s.target.throughput().mxm_rows)},
                        {"page_bank_count", s.target.memory().banks_per_slice},
                        {"page_storage_slices", s.array(slices(p))}});
    } else if (text(p,"kind") == "fp16_depthwise_kernel4") {
      // Keep the existing packed four-tap kernel, but assign its C2C upload
      // directly to eight queues outside the overlapping projection/page slot.
      last[{-2,index}]=directLastUse;
      p=allocate({-2,index},t,text(p,"hemisphere"),1,p,forbiddenQueues);
    } else if (text(p,"kind") == "fp16_vxm_gamma_broadcast") {
      last[{-2,index}] = directLastUse;
      if(nativeBroadcast) {
        // Planar RMSNorm reads one coefficient vector per cycle. Keep the
        // C2C broadcast in its final, lifetime-safe two-plane home.
        p=allocate({-2,index},t,"both",0,p,forbiddenQueues);
      } else {
      // Keep later normalization weights in more, shorter SRAM segments.
      // At use time copy the broadcast rows to the native two-segment home.
      auto prototype = s.change(p,J{{"slices",s.array(range(8))},
          {"hemisphere","west"},{"bank",1},{"base_row",0},
          {"instruction_count",(t.size()+3)/4}});
      p = allocate({-2,index},t,"west",0,prototype);
      }
    } else if (text(p,"kind") == "fp16_projection_bias_x4") {
      // All immutable biases are initialized up front, but retire after
      // their final attention batch. Later FFN temporaries may reuse them.
      I finalUse = directLastUse;
      for (I ni=0; ni<I(planner.nodes.size()); ++ni)
        for (const auto &candidate : planner.nodes[ni].inputs)
          if (candidate.external() && candidate.dtype == t.dtype
              && candidate.shape == t.shape && candidate.data == t.data
              && (candidate.constant == t.constant || (!planner.isArgument(candidate) && !planner.isArgument(t))))
            finalUse = std::max(finalUse,ni);
      last[{-2,index}] = finalUse;
      p = allocate({-2,index},t,text(p,"hemisphere"),1,p);
    } else if (p.get("dense_attention_role")) {
      // The dense kernels consume specialized native word layouts. External
      // arguments have an ordinary planar C2C home and are materialized by
      // the same compiler transport path as an on-chip producer.
      last[{-2,index}] = directLastUse;
      p = allocate({-2,index},t,"east",1,{},forbiddenQueues);
    } else if (scalar(p) || text(p, "kind") == "fp16_pair_planar" ||
               text(p, "kind") == "fp16_mxm_activation_planar" ||
               text(p, "kind") == "fp16_mxm_distributed_16" ||
               text(p, "kind") == "fp32_quad_planar" ||
               ((resolveOverlapNative || fixedSourceBinding) &&
                (text(p,"kind")=="token_partition_planar" ||
                 text(p,"kind")=="token_partition_east_first_planar"))) {
      last[{-2, index}] = directLastUse;
      try {
        p = allocate({-2, index}, t, text(p, "hemisphere"), !scalar(p),
                   forbiddenQueues.empty() && text(p,"kind")!="token_partition_east_first_planar" &&
                       text(p,"kind")!="token_partition_planar" && !(text(p,"kind")=="fp16_pair_planar" && slices(p).size()>2)
                       ?mlir::DictionaryAttr{}:p,forbiddenQueues,{}, {},false,preferInwardTap,false,waveSource);
      } catch(const GraphSramAllocationFailure&) {
        // A mirrored immutable vector need not occupy both fabrics from
        // program start. Retain a single-side planar upload and let the
        // ordinary graph transport materialize both sides at its consumer.
        // This is a storage fallback, not a relaxation of consumer queues.
        if(!s.planarTransport() || text(original,"hemisphere")!="both" ||
           text(original,"kind")!="fp32_quad_planar" ||
           t.shape.size()!=2 || t.shape[0]!=1)throw;
        p=allocate({-2,index},t,"east",1,
            s.change(original,J{{"hemisphere","east"}}));
      }
    } else {
      I row = 512;
      for (auto h : {"east", "west"})
        if (text(p, "hemisphere") == h || text(p, "hemisphere") == "both")
          for (I slice : slices(p)) {
            auto key = std::make_pair(std::string(h), slice);
            row = std::max(row, staticEnd[key]);
            for (auto r : native[key])
              row = std::max(row, r.second);
            // Immutable native-format operands are uploaded before execution.
            // Keep them clear of every bank-1 workspace, including raw Q/K
            // staging used before their own projection consumes the bias.
            for (auto r : nativeTimed[key])
              row = std::max(row, r.end);
          }
      // Generic planar inputs were allocated through live[], not staticEnd.
      // Native-format constants uploaded later must also avoid those inputs.
      for (const auto &entry : live) {
        const auto occupied = entry.second;
        if (field(occupied, "bank") != 1) continue;
        const auto side = text(occupied, "hemisphere");
        if (side != "both" && text(p, "hemisphere") != "both"
            && side != text(p, "hemisphere")) continue;
        const auto occupiedSlices = slices(occupied);
        if (llvm::any_of(slices(p), [&](I slice) {
              return llvm::is_contained(occupiedSlices, slice);
            }))
          row = std::max(row, field(occupied, "base_row")
                             + field(occupied, "instruction_count"));
      }
      if (row + field(p, "instruction_count") >
          s.target.memory().sram_depth_rows)
        throw std::runtime_error("immutable binding exceeds SRAM: " + name);
      if (weightPingPong && row+field(p,"instruction_count")>weightPolicy.base_row
          && llvm::any_of(slices(p),[&](I slice){return weightSlotSlices.count(slice)!=0;}))
        throw std::runtime_error("immutable binding overlaps weight ping-pong slot: " + name);
      p = s.change(p, J{{"bank", 1}, {"base_row", row}});
      for (auto h : {"east", "west"})
        if (text(p, "hemisphere") == h || text(p, "hemisphere") == "both")
          for (I slice : slices(p))
            staticEnd[{h, slice}] = row + field(p, "instruction_count");
      live[{-2, index}] = p;
      last[{-2, index}] = directLastUse;
    }
    inputs.push_back(t);
    s.function.insertArgument(s.function.getNumArguments(), type(&s.context, t),
                              mlir::DictionaryAttr{}, s.loc);
    auto binding =
        s.binding(t, p, "input", index, name,
                  s.function.getArgument(s.function.getNumArguments() - 1));
    Static result{p, index, binding};
    statics.emplace(std::move(identity), result);
    return result;
  }
