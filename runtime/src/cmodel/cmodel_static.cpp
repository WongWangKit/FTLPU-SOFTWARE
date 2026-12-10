#include "ftlpu/system/tsp_slice_system.hpp"

static_assert(ftlpu::TspSliceSystem::kMxmCount >= ftlpu::hw::kHemispheres,
    "FTLPU CModel must expose at least one MXM per hemisphere");
