V concurrentReadPorts(const Node &node,I input) const {
  V peers;
  for (I j=0;j<I(node.inputs.size());++j)
    if (separatePlanarPorts(node,input,j)) peers.push_back(j);
  return peers;
}

// One consumer port may be fed by many source regions. Layout selection
// happens once per port. Each edge then gets a source-specific contract,
// including queue requirements, geometry and ownership. No concrete MEM
// addresses are carried across this boundary.
struct OperandHandoff {
  Key port, source;
  llvm::StringRef contract;
  mlir::DictionaryAttr ports;

  bool stagesInput() const { return contract.starts_with("gather_"); }
  llvm::StringRef kind() const {
    if (contract.empty()) return "existing_lowering";
    if (stagesInput()) return "copy";
    return contract=="stream_transpose_words" ? "sr_forward" : "direct_read";
  }

  llvm::StringRef reason() const {
    if (contract.empty()) return "specialized reader of this logical region";
    return
      contract=="read_sibling_projection_word" ? "consume a complete local word from the corresponding MXM result bank" :
      contract=="read_local_score_stripes" ? "read the native MXM drain on its local hemisphere, one queue pair per chain" :
      contract=="gather_single_side_projection_input" ? "stage single-sided activation words on the two native MXM read ports" :
      contract=="read_flash_query_words" ? "read aligned channel words at their producers using queues independent of the other Flash ports" :
      contract=="read_resident_flash_kv" ? "the preceding Flash tile consumed the same logical K/V view on the same port" :
      contract=="gather_flash_kv_tile" ? "prepare head-partitioned K/V words in the lane order required by the Flash port" :
      contract=="gather_projection_peer_words" ? "read each native MXM word locally and copy only its missing peer once per page family" :
      contract=="gather_scalar_rows" ? "broadcast the selected FP32 scalar to every channel lane of the consumer row" :
      contract=="gather_scalar_vxm_channels" ? "unpack channel words from the saved producers into the scalar VXM input port" :
      contract=="gather_reduction_word_lanes" ? "transpose complete mirrored words on the reader side and drain the lanes at the saved scalar offsets" :
      contract=="gather_scalar_vector_rows" ? "pack complete FP32 reduction rows into the VXM channel-word port" :
      contract=="gather_scalar_projection_rows" ? "pack complete rows of scalar BF16 tile results into the MXM channel-word port" :
      contract=="gather_paired_fifo_rows" ? "all paired MXM weight readers consume local rows only, transpose each row tile once on its owning hemisphere" :
      contract=="gather_mirrored_fifo_tiles" ? "stream complete BF16 transpose tiles across source boundaries using independent MEM read and write queues" :
      stagesInput()?"assemble the saved producer ranges at the consumer port":"read the saved view of the native producer result";
  }
};

OperandHandoff describeOperand(Key port,Key src,llvm::StringRef contract) const {
  const auto [n,i]=port;
  const auto &node=planner.nodes.at(n);
  const auto &v=node.inputs.at(i);
  mlir::Builder b(&s.context);
  if (contract.empty()) return {port,src,contract,b.getDictionaryAttr({})};
  mlir::NamedAttrList ports;
  ports.set("contract",b.getStringAttr(contract));
  if(contract=="read_local_score_stripes")
    ports.set("stripe",b.getI64IntegerAttr(scoreStripe.at(src)));
  if(contract=="read_local_packed_update" && packedChains.count(n)) {
    const auto &spec=packedChains.at(n);
    if(i==0)ports.set("column_chain",b.getI64IntegerAttr(spec.columns.at(src)));
    else ports.set("coefficient_taps",b.getI64IntegerAttr(spec.count));
  }
  if(contract=="gather_paired_fifo_rows")
    ports.set("east_first_rows",b.getI64IntegerAttr(ftlpu::sxm_fifo::width));
  if(contract=="gather_mirrored_fifo_tiles" || contract=="gather_paired_fifo_rows")
    ports.set("distinct_destination_queues",b.getBoolAttr(true));
  if (auto route=scalarPackRoute(src,node,i,contract); !route.empty())
    ports.set("wide_scalar_pack",b.getStringAttr(route));
  if (contract=="gather_shared_scalar_table") ports.set("scalar_table",scalarTableGeometry(node,i));
  if (auto queues=serialVectorQueueContract(node,i,contract)) ports.set("read_queues",queues);
  if (auto geometry=serialReadGeometry(node,i,contract)) ports.set("planar_read",geometry);
  if (contract=="read_segmented_mxm_rhs") {
    ports.set("k_rows_per_head",b.getI64IntegerAttr(v.shape.front()/2));
    ports.set("distinct_from_mxm_ports",b.getUnitAttr());
  }
  if (contract=="read_flash_query_words") {
    ports.set("local_read",projectionWordOwner(src));
    ports.set("exclude_flash_workspaces",b.getUnitAttr());
  }
  if (contract=="gather_flash_kv_tile" || contract=="read_resident_flash_kv") {
    const auto layout=fc::plan::flashKvLayout(i);
    ports.set("lane_axis",b.getStringAttr(layout.laneAxis));
    ports.set("even_head_side",b.getStringAttr(layout.evenHeadSide));
    if (contract=="read_resident_flash_kv") ports.set("resident_from",b.getI64IntegerAttr(n-1));
  }
  if (contract=="gather_projection_peer_words" || contract=="read_mirrored_projection_words") {
    ports.set("replica_family",b.getI64IntegerAttr(node.projectionPageFamily));
    ports.set("local_read",projectionWordOwner(src));
    if (contract=="gather_projection_peer_words") ports.set("peer_copy",b.getStringAttr("once_per_family"));
  }
  if (contract=="read_local_packed_update" || contract=="read_independent_fp32_matrix" ||
      contract=="read_local_sum_rhs")
    ports.set("distinct_from_inputs",b.getArrayAttr({b.getI64IntegerAttr(1-i)}));
  if (contract=="read_contiguous_vector_rows")
    ports.set("distinct_from_inputs",b.getDenseI64ArrayAttr(concurrentReadPorts(node,i)));
  return {port,src,contract,ports.getDictionary(&s.context)};
}

// Replay uses the descriptor reconstructed from the Kernel. The saved
// dictionary is evidence only. Never bind unchecked attributes from it.
void bindOperandHandoff(const OperandHandoff &handoff,mlir::DenseI64ArrayAttr runs) {
  const auto &[port,source,contract,ports]=handoff;
  if (contract.empty()) return;
  if (contract=="gather_fifo_capture_words" ||
      contract=="read_fifo_east_words" || contract=="read_fifo_west_words")
    savedFifoReadSides[port.first]=contract=="gather_fifo_capture_words"?-1:
                                   int(contract=="read_fifo_west_words");
  if (contract=="gather_scalar_columns" || contract=="gather_scalar_word_lanes" ||
      contract=="gather_reduction_word_lanes")
    scalarColumnGathers.insert({port,source});
  if (auto route=ports.getAs<mlir::StringAttr>("wide_scalar_pack"))
    selectedPackRoutes[{port,source}]=route.getValue().str();
  if (contract==graphNativeReadPort(planner.nodes[port.first],port.second)) {
    graphNativeReadPorts[port]=contract.str();
    if (contract=="read_mirrored_matrix_words" || contract=="gather_unique_matrix_rows")
      matrixJoinReadViews[port]=ports.getAs<mlir::DictionaryAttr>("planar_read");
  } else if (contract=="read_sibling_projection_word" ||
             contract=="read_mxm_weight_columns" || contract=="read_mirrored_product_operand" ||
             contract=="read_serial_vector_words" || contract=="read_serial_identity" ||
             contract=="read_mirrored_solve_matrix")
    serialMatrixReads[port]={contract.str(),ports.getAs<mlir::DictionaryAttr>("planar_read"),
                             ports.getAs<mlir::DictionaryAttr>("read_queues")};
  else if (contract=="read_contiguous_vector_rows") {
    for (I j:ports.getAs<mlir::DenseI64ArrayAttr>("distinct_from_inputs").asArrayRef())
      competingReadPorts[source].insert({port.first,j});
    contiguousRowReads[port]={source,runs.asArrayRef()[1]/s.target.memory().bytes_per_word};
  }
  else if (contract=="read_local_packed_update") boundPackedUpdates.insert(port.first);
  else if (contract=="read_mirrored_mxm_lhs") mxmWholeLhsReads.insert(port);
  else if (contract=="gather_shared_scalar_table")
    plannedScalarTables[port]=ports.getAs<mlir::DictionaryAttr>("scalar_table");
  else if (contract=="read_partitioned_k_sum") mxmPartialReads.insert(port);
  else if (contract=="read_segmented_mxm_rhs") {
    auto values=runs.asArrayRef();
    mxmRhsReads[port][source]=V(values.begin(),values.end());
  } else if (contract=="read_flash_query_words")
    flashQueryReaders[source].insert(port.first);
  else if (contract=="read_resident_flash_kv" || contract=="gather_flash_kv_tile") {
    flashKvPreparation[port]=field(ports,"resident_from",-1);
    // The FU always reads the designated K/V port, including on reuse.
    explicitGathers.insert(port);
  } else if (contract=="read_local_sum_rhs") {
    const auto &node=planner.nodes.at(port.first);
    if(!localRowSum(port.first,true))
      throw std::runtime_error("unproved local sum RHS at "+node.name);
    auto region=pageSumRegion(node.inputs.at(1),0,node.pairedColumnReader==1);
    if (port.second!=1 || source!=region.source ||
        !localSumRhs.emplace(port.first,region).second)
      throw std::runtime_error("invalid native sum RHS at "+node.name);
    const auto r=node.inputs[0].refs.front();
    const Key peer{r.node,r.output};
    independentMatrixPeers[source].insert(peer);
    independentMatrixPeers[peer].insert(source);
  } else if (contract=="read_independent_fp32_matrix") {
    independentMatrixPorts[port]=source;
    const auto peer=planner.nodes[port.first].inputs[1-port.second].refs.front();
    independentMatrixPeers[source].insert({peer.node,peer.output});
  } else if (contract=="gather_projection_peer_words" ||
             contract=="read_mirrored_projection_words") {
    stripedProjectionPorts.insert(port);
    projectionWordOwners[source]=ports.getAs<mlir::DictionaryAttr>("local_read");
  } else if (contract=="read_repeated_projection_row")
    repeatedProjectionRows.insert(port);
  else if (contract=="read_projection_words")
    projectionWordReaders[source].insert(port.first);
  else if (handoff.stagesInput()) explicitGathers.insert(port);
  else if (contract=="read_paired_projection_word") pairedProjectionReads.insert(port);
  else if (contract=="read_striped_conv_window" || contract=="read_planar_conv_window")
    convWindowReads[port]=contract=="read_striped_conv_window";
  else if (handoff.kind()=="direct_read")
    stateFeedbackReads[port]={source,contract=="read_gate_row" || contract=="read_packed_coefficient_row"};
}

// A native add reads one pair per group. Encoding and replay both prove
// complete SSA coverage before exporting the same coordinates to placement.
struct PageSumHandoff {
  fc::plan::PageSumRegion region;
  mlir::DictionaryAttr view, ports;
};

PageSumHandoff describePageSum(Key port,I group) const {
  const auto &node=planner.nodes.at(port.first);
  const I i=port.second;
  const auto &v=node.inputs.at(i);
  const I pairWidth=2*s.target.memory().bytes_per_word;
  if (v.shape.size()!=2 || pairWidth<=0 || group<0 || group>=v.shape[1]/pairWidth)
    throw std::runtime_error("invalid partial-sum group at "+node.name);
  mlir::Builder b(&s.context);
  auto region=pageSumRegion(v,group);
  auto view=b.getDictionaryAttr({
      b.getNamedAttr("kind",b.getStringAttr("fp32_page_sum_pair")),
      b.getNamedAttr("source_row",b.getI64IntegerAttr(region.row)),
      b.getNamedAttr("source_column",b.getI64IntegerAttr(region.column)),
      b.getNamedAttr("rows",b.getI64IntegerAttr(region.rows)),
      b.getNamedAttr("consumer_pair",b.getI64IntegerAttr(group)),
      b.getNamedAttr("pair_count",b.getI64IntegerAttr(v.shape[1]/pairWidth))});
  mlir::NamedAttrList constraints;
  constraints.set("read_heads",b.getStringAttr("east_and_west_local"));
  constraints.set("result_heads",b.getStringAttr("opposite"));
  constraints.set("distinct_from_input",b.getI64IntegerAttr(1-i));
  if (node.inactiveSumSide>=0 && group+1==v.shape[1]/pairWidth) {
    constraints.set("inactive_head",b.getStringAttr(node.inactiveSumSide?"west":"east"));
    constraints.set("inactive_replays_pair",b.getI64IntegerAttr(0));
  }
  return {region,view,constraints.getDictionary(&s.context)};
}
