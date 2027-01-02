#pragma once

#include "ftlpu/software/runtime/binary.hpp"
#include <algorithm>
#include <cstdint>
#include <map>

namespace ftlpu::software::runtime::planar_ingress {

// An ingress proof names a real hemisphere, SRAM bank and slice. Check
// the packed shape as well as the annotated length. Never move a host
// write over an uncharacterized read, copy, relocation or page transfer.
struct Span {
    std::int64_t first, end;
    bool overlaps(Span other) const { return first<other.end && other.first<end; }
};

inline bool static_image(const BinaryProgram& image) {
    const auto& h=image.hardware;
    const auto depth=std::min(h.sram_depth_rows,h.words_per_bank);
    if (h.hemispheres!=2 || h.slices_per_hemisphere!=hw::kMemSliceColumns ||
        h.banks_per_slice!=hw::kMemBanksPerSlice || h.bytes_per_word!=hw::kSramRowBytes ||
        !depth || depth>hw::kSramDepthRows) return false;
    if (image.queue_control_protocol || !image.barrier_events.empty() ||
        !image.barriers.empty() || image.queue_link_source.required ||
        image.transport_overlap_protocol || !image.native_blocks.empty() ||
        !image.weight_page_uses.empty() || !image.transport_queues.empty() ||
        !image.routing_descriptors.empty() || !image.queue_link_source.queues.empty() ||
        !image.address_relocations.empty() || !image.scale_relocations.empty()) return false;
    for(const auto& q:image.queues)
        if(q.kind==QueueKind::C2cDma || q.kind==QueueKind::C2cTx ||
           q.kind==QueueKind::C2cRx || q.kind==QueueKind::Routing)return false;
    for(const auto& b:image.bindings)
        if (b.initializer!=BindingInitializer::None || b.paged_weight || b.role=="prefetch.input")
            return false;
    return true;
}

template<class Visitor>
bool visit(const BinaryBinding& b,std::int64_t depth,Visitor fn) {
    if (b.bank>=hw::kMemBanksPerSlice || !b.hemisphere_mask || b.hemisphere_mask>3 ||
        b.base_row<0 || b.instruction_count<1 || b.instruction_count>depth ||
        b.base_row>depth-b.instruction_count || b.address_stride!=1 ||
        b.paged_weight || !b.pieces.empty() || b.initializer!=BindingInitializer::None ||
        b.word_lane_rotation || b.shape.size()!=2) return false;
    const auto rows=b.shape[0],cols=b.shape[1];
    const bool scalar=b.layout==BindingLayout::Fp32ScalarBroadcastPlanar;
    const bool half=b.layout==BindingLayout::Fp16PairPlanar;
    const std::uint64_t lanes=scalar?1:hw::kSramRowBytes;
    const std::uint64_t bytes=half?2:4;
    if ((!half && !scalar && b.layout!=BindingLayout::Fp32QuadPlanar) ||
        (half && b.element_type!=BindingElementType::BF16 && b.element_type!=BindingElementType::F16) ||
        (!half && b.element_type!=BindingElementType::F32) ||
        b.slices.size()!=bytes || !rows || !cols || rows>std::uint64_t(depth) ||
        1+(cols-1)/lanes>std::uint64_t(b.instruction_count)/rows ||
        b.byte_size!=bytes*rows*cols) return false;
    for (std::size_t i=0;i<b.slices.size();++i) {
        const auto sl=b.slices[i];
        if (sl>=hw::kMemSliceColumns ||
            std::find(b.slices.begin(),b.slices.begin()+i,sl)!=b.slices.begin()+i) return false;
        for (unsigned side=0;side<2;++side) if (b.hemisphere_mask & (1u<<side))
            fn(InstructionControlUnit::mem_queue(static_cast<Hemisphere>(side),sl,b.bank),
               Span{b.base_row,b.base_row+b.instruction_count});
    }
    return true;
}

inline bool independent(const BinaryProgram& image,const BinaryBinding& candidate) {
    const auto depth=std::min(image.hardware.sram_depth_rows,image.hardware.words_per_bank);
    std::map<std::size_t,Span> spans;
    if (!visit(candidate,depth,[&](auto port,Span rows){spans.emplace(port,rows);}))return false;
    bool clean=true,matched=false;
    for (const auto& b:image.bindings) {
        if (b.access!=BindingAccess::Input)continue;
        if (b.index==candidate.index) {
            if(matched)return false;
            matched=true;
            continue;
        }
        if (!visit(b,depth,[&](auto port,Span rows) {
            auto it=spans.find(port);
            if(it!=spans.end() && it->second.overlaps(rows))clean=false;
        }) || !clean)return false;
    }
    return clean && matched;
}

} // namespace ftlpu::software::runtime::planar_ingress
