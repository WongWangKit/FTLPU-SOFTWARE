// Schedule only the serialized Stream graph, without reopening any upstream IR.
mlir::LogicalResult scheduleStreamGraph(mlir::func::FuncOp f) {
    try {
        if(!f->hasAttr("ftlpu.artifact_directory"))
            throw std::runtime_error("Stream graph requires an artifact directory");
        auto directory=std::filesystem::absolute(f->getAttrOfType<mlir::StringAttr>("ftlpu.artifact_directory").getValue().str());
        auto parent=f->getParentOfType<mlir::ModuleOp>();
        auto physical=schedule_bound_stream(f,directory);
        auto generated=*physical->getOps<mlir::func::FuncOp>().begin();
        f.getBody().takeBody(generated.getBody());
        f.setType(generated.getFunctionType());
        f->removeAttr("ftlpu.stream_graph");
        f->removeAttr("ftlpu.physical_graph");
        f->removeAttr("ftlpu.origin_report");
        f->removeAttr("ftlpu.bound_output_allocations");
        f->removeAttr("ftlpu.bound_half_readers");
        f->removeAttr("ftlpu.bound_peer_relays");

        for (auto a:(*physical)->getAttrs()) parent->setAttr(a.getName(),a.getValue());
        std::error_code ec;
        llvm::raw_fd_ostream schedule((directory/"decoder_layer.schedule.mlir").string(),ec);
        if (ec) throw std::runtime_error(ec.message());
        parent.print(schedule);
        schedule.close();
        if (schedule.has_error()) throw std::runtime_error("could not write physical schedule");
        return mlir::success();
    } catch (const std::exception &e) {
        return f.emitError(e.what());
    }
}
