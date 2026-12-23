void emitProjectionReplicas(I ni) {
  auto found=projectionReplicas.find(ni);if(found==projectionReplicas.end())return;
  s.transportReason="projection_remote_replication";
  for(const auto &copy:found->second)
    s.scalarDomain(copy.source,copy.destination,copy.sourceRow-field(copy.source,"base_row"),
        copy.destinationRow-field(copy.destination,"base_row"),
        Domain{{copy.count,copy.blocks,1},{1,copy.sourceStep,0},{1,copy.destinationStep,0}});
  s.transportReason="consumer_layout_conversion";
}
