#pragma once
#include "ftlpu/software/runtime/macro_bitstream.hpp"

namespace ftlpu::software::runtime {
// Link-time indices are already resolved. Runtime expert bindings still
// reference physical descriptor ordinals and must never be renumbered.
MemMacroBitstream physical_mem_image(const QueueProgram& queue,
                                    bool preserve_record_indices = false);
}
