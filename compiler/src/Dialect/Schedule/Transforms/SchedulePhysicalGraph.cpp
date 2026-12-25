#include "PhysicalStreamContext.hpp"
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
#include "ftlpu/vxm/program.hpp"
#endif

namespace {
// Only Stream to Schedule lowering can instantiate this emitter. Neither
// the source Kernel nor a selected Plan exists at this boundary.
class StreamScheduler final : public PhysicalContext {
public:
  using PhysicalContext::PhysicalContext;
#include "ScheduleStreamTransfers.inc"
#include "PhysicalRegionSchedule.inc"
#include "GraphRegionPlacement.inc"
#include "GraphPrivateStreamAllocation.inc"
#include "DenseAttentionTransport.inc"
#include "PlanarFifoTranspose.inc"
#include "VideoGatherSchedule.inc"
#include "ProjectionNativeAddresses.inc"
#include "RotaryPlanarSchedule.inc"
#include "ProjectionBiasSchedule.inc"
#include "PairedProjectionSum.inc"
#include "PlanarRmsNormSchedule.inc"
#include "WideBf16ProductSchedule.inc"
#include "RotaryTilePipeline.inc"
#include "PhysicalStreamGraph.inc"
#include "LoadedPanelPipeline.inc"
#include "ColumnPageReduction.inc"
#include "ElasticPageCuts.inc"
#include "ScheduleStreamRegions.inc"
};
} // namespace

mlir::OwningOpRef<mlir::ModuleOp>
ftlpu::compiler::schedule_bound_stream(mlir::func::FuncOp flow, const fs::path &directory) {
  auto target = fc::target::LPUTargetModel::from_operation(flow);
  if (mlir::failed(target))
    throw std::runtime_error("invalid physical target");
  PhysicalGraph graph(*flow.getContext(), *target);
  StreamScheduler physical(graph, directory);
  physical.schedulePhysical(flow);
  return std::move(physical.s.module);
}
