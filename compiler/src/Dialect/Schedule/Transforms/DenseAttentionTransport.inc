bool moveDenseAttention(mlir::DictionaryAttr src, mlir::DictionaryAttr dst,
    const V &sourceShape, const V &destShape, const V &ix, const V &pos) {
  const auto native = [](mlir::DictionaryAttr p) {
    const auto paired = p.getAs<mlir::BoolAttr>("hemisphere_paired");
    if (p.get("dense_attention_role") && text(p,"dense_attention_role") == "context" && text(p,"kind") == "fp16_pair_planar"
        && (!paired || !paired.getValue()))
      return false;
    return static_cast<bool>(p.getAs<mlir::StringAttr>("dense_attention_role"));
  };
  if (!native(src) && !native(dst)) return false;
  if (ix.size() != pos.size())
    throw std::runtime_error("dense attention transport has inconsistent view indices");
  struct CopyGroup {
    mlir::DictionaryAttr source, destination;
    V sourceShape, destinationShape, indices, positions;
  };
  std::vector<CopyGroup> groups;
  for (size_t i = 0; i < ix.size(); ++i) {
    auto from = densePhysical(src, sourceShape, ix[i]);
    auto to = densePhysical(dst, destShape, pos[i]);
    auto group = std::find_if(groups.begin(), groups.end(), [&](const CopyGroup &candidate) {
      return candidate.source == from.home && candidate.destination == to.home
          && candidate.sourceShape == from.shape && candidate.destinationShape == to.shape;
    });
    if (group == groups.end()) {
      groups.push_back({from.home, to.home, from.shape, to.shape, {}, {}});
      group = std::prev(groups.end());
    }
    group->indices.push_back(from.index);
    group->positions.push_back(to.index);
  }
  for (const auto &group : groups) {
    auto source=group.source;
    // A mirrored K producer can supply either fabric. A same-column bank
    // change has no local SR tap: read the existing opposite-side replica
    // directly instead of making a temporary round trip through MEM.
    if(dst.get("dense_attention_role") && text(dst,"dense_attention_role")=="flash_key" &&
        text(source,"kind")=="fp16_pair_planar" && text(source,"hemisphere")=="both") {
      const auto side=text(group.destination,"hemisphere");
      auto local=s.change(source,J{{"hemisphere",side}});
      auto remote=s.change(source,J{{"hemisphere",side=="east"?"west":"east"}});
      if(s.directPassiveCopy(local,group.destination))source=local;
      else if(s.directPassiveCopy(remote,group.destination))source=remote;
    }
    move(source, group.destination, group.sourceShape, group.destinationShape,
        group.indices, group.positions);
  }
  return true;
}
