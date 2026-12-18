// Emit an already-proven logical access domain. The domain comes from the
// graph/layout planner; this layer neither infers views nor creates copies.
inline void emitPlanarReadDomain(mlir::IRRewriter& r,mlir::Location loc,
    const target::LPUTargetModel& target,int64_t cycle,int64_t physicalSlice,
    int64_t base,int64_t stream,int64_t bank,
    const analysis::PlanarReadPlan& access,int64_t columns,int64_t columnPeriod=0) {
  direct_domain_detail::emitMemDomain(r,loc,target,cycle,physicalSlice,"read",
      base+access.offset,stream,access.rowChunk,1,access.rowStride,
      access.rows/access.rowChunk,access.rowChunk,access.groupStride,
      columns,columnPeriod?columnPeriod:access.rows,access.columnStride,-1,bank);
}
