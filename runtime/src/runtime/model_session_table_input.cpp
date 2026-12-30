#include "ftlpu/software/runtime/model_session.hpp"
#include "ftlpu/software/runtime/c2c_packet_routes.hpp"
#include <chrono>

namespace ftlpu::software::runtime {

std::size_t ModelSession::run_ddr_store(const BinaryProgram& program) {
    if (!loaded_ || !c2c_system_ || package_.executables.empty() ||
        program.target_abi!=package_.executables.front().program.target_abi)
        throw std::invalid_argument("DDR store target does not match session");
    auto& system=*c2c_system_;
    auto& icu=system.chip().icu();
    std::size_t vectors=0;
    for(const auto& q:program.queues) {
        if(q.kind==QueueKind::Mem)continue;
        if(q.kind==QueueKind::C2cTx) {
            if constexpr (AxiProfile::distributed) {
                for(const auto& command:q.commands) {
                    if(command.instruction_kind!=InstructionKind::C2cEndpoint)continue;
                    const auto tx=C2cIcuPacketCodec::decode_tx(
                        decode_c2c_raw_word(command, InstructionKind::C2cEndpoint));
                    if(hemisphere_index(tx.endpoint_hemisphere)!=q.index ||
                       tx.lane>=program.hardware.c2c_streams_per_direction ||
                       !c2cDataRoute(tx.lane,tx.fabric_stream))
                        throw std::invalid_argument("DDR store TX requires an active D port and its East SR");
                }
            }
            continue;
        }
        if(q.kind!=QueueKind::C2cDma)throw std::invalid_argument("unexpected DDR store queue");
        for(std::size_t i=0;i<q.commands.size();++i) {
            if(q.commands[i].instruction_kind!=InstructionKind::C2cDma)continue;
            const auto packet=decode_c2c_dma_icu_packet(q,i);
            const auto dma=C2cIcuPacketCodec::decode_dma(packet);
            if(dma.direction!=C2cDmaDirection::C2cToDdr4)throw std::invalid_argument("expected DDR writer");
            if(AxiProfile::distributed && (hemisphere_index(dma.endpoint_hemisphere)!=q.index ||
                dma.lane>=program.hardware.c2c_streams_per_direction ||
                dma.ddr4_address%AxiProfile::beat || !dma.address_stride_bytes ||
                dma.address_stride_bytes%AxiProfile::beat))
                throw std::invalid_argument("DDR store requires an active D port and beat-aligned address and stride");
            vectors+=dma.vector_count;
            i+=C2cDmaIcuPacket::kWordCount-1;
        }
    }
    if(!vectors)throw std::invalid_argument("empty DDR store program");
    system.clear_completed_program();
    load_queue_programs_into_icu(program.queues,icu,program.hardware.mxms_per_hemisphere,nullptr,false);
    if(execution_trace_enabled_) {
        runtime_.begin_external_execution_trace_segment(program,execution_trace_cycle_cursor_,execution_trace_has_segment_);
        execution_trace_has_segment_=true;
    }
    const auto before=system.ddr4().write_bytes_transferred();
    std::size_t elapsed=0;
    const auto ready=[&] {
        if(!system.ddr4().idle() || system.ddr4().write_bytes_transferred()-before!=vectors*hw::kPhysicalVectorBytes)return false;
        for(const auto& q:program.queues) {
            const auto h=static_cast<Hemisphere>(q.index);
            if(q.kind==QueueKind::Mem && !icu.mem_iq(q.index).done())return false;
            if(q.kind==QueueKind::C2cTx && (!icu.c2c_tx_iq(h).done() || !system.chip().c2c_endpoint(h).tx().idle()))return false;
            if(q.kind==QueueKind::C2cDma && (!icu.c2c_dma_iq(h).done() || !system.dma(h).idle()))return false;
        }
        return true;
    };
    while(!ready()) {
        if(elapsed>std::max<std::size_t>(4096,vectors*512))
            throw std::runtime_error("DDR store timeout, written="+std::to_string(system.ddr4().write_bytes_transferred()-before)+
                " expected="+std::to_string(vectors*hw::kPhysicalVectorBytes));
        system.tick();
        if(execution_trace_enabled_)runtime_.sample_external_execution_trace_cycle(elapsed);
        ++elapsed;
    }
    if(execution_trace_enabled_)runtime_.record_execution_trace_interval(0,elapsed,"C2C.DeviceStore","bytes="+std::to_string(vectors*hw::kPhysicalVectorBytes));
    execution_trace_cycle_cursor_+=elapsed;
    pre_execution_icu_programs_.push_back(program);
    stats_.c2c_egress_cycles+=elapsed;stats_.c2c_egress_bytes+=vectors*hw::kPhysicalVectorBytes;
    return elapsed;
}

void ModelSession::set_table_input(std::string name, RowTableInput table) {
    if (!loaded_ || !c2c_system_) throw std::logic_error("table input requires a loaded C2C session");
    if (c2c_system_->chip().fast_timing()) {
        if (table.index_ddr_base)
            throw std::invalid_argument("Fast incompatible with device-indexed row tables");
        for (const auto& page : table.linked_pages)
            for (const auto& segment : page.segments)
                if (segment.row_index.row_limit)
                    throw std::invalid_argument("Fast incompatible with indexed DMA");
    }
    const auto* metadata=find_value_metadata(name);
    if(!metadata || !metadata->external_input || metadata->element_type!=BindingElementType::BF16)
        throw std::invalid_argument("table input must name an external BF16 value");
    host_input_overrides_.erase(name);values_.erase(name);prefetched_inputs_.erase(name);indexed_weights_.erase(name);
    table_inputs_[std::move(name)]=std::move(table);
}

void ModelSession::upload_table_input(const BinaryBinding& binding, const RowTableInput& table,
                                    const ExecutableHardwareConfig& hardware) {
    std::vector<C2cWeightPage> dynamic_pages;
    if (table.linked_pages.empty()) {
        const auto start=std::chrono::steady_clock::now();
        dynamic_pages=plan_row_table_ingress(binding,table,hardware);
        stats_.table_address_plan_us+=std::size_t(std::chrono::duration<double,std::micro>(
            std::chrono::steady_clock::now()-start).count());
    }
    const auto& pages=table.linked_pages.empty() ? dynamic_pages : table.linked_pages;
    stats_.table_input_rows+=table.index_ddr_base ? table.device_index_count : table.indices.size();
    for(const auto& page:pages) {
        c2c_system_->clear_completed_program();
        weight_pager_->enqueue(page);
        pre_execution_icu_programs_.push_back(weight_pager_->last_enqueued_program());
        std::size_t vectors=0;
        for(const auto& segment:page.segments)vectors+=segment.vector_count;
        const bool indexed=std::ranges::any_of(page.segments,[](const auto& s){return s.row_index.row_limit!=0;});
        const auto elapsed=wait_for_standalone_weight_page(std::max<std::size_t>(4096,vectors*256),indexed);
        if (collect_stats_ && elapsed) stats_.online.mark_input(execution_trace_cycle_cursor_ - elapsed);
        if(execution_trace_enabled_ && elapsed)runtime_.record_execution_trace_interval(
            0,std::int64_t(elapsed),"C2C.TableLookup","binding="+std::to_string(binding.index)+
            " segments="+std::to_string(page.segments.size())+" bytes="+std::to_string(vectors*hw::kPhysicalVectorBytes));
        stats_.c2c_ingress_cycles+=elapsed;stats_.table_input_cycles+=elapsed;
        stats_.c2c_ingress_bytes+=vectors*hw::kPhysicalVectorBytes;
        stats_.table_input_physical_bytes+=vectors*hw::kPhysicalVectorBytes;
        weight_pager_->retire();
    }
}
} // namespace ftlpu::software::runtime
