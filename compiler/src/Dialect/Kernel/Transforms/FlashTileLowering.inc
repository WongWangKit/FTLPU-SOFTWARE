// Select by shape and target, never by model/test name. Multi-KV-tile online
// attention retains the existing general path until it has its own tile DAG.
bool nativeFlashTileEligible(const Tensor& q,const Tensor& k,const Tensor& v,I position) {
    const auto wide=policies.getAs<mlir::BoolAttr>("ftlpu.sxm_wide");
    return wide && wide.getValue() && position==0 && q.shape[1]==32 && k.shape[1]==32
        && k.shape==v.shape && q.shape[3]==k.shape[3]
        && q.dtype=="bf16" && k.dtype=="bf16" && v.dtype=="bf16"
        && k.shape[2]%2==0 && q.shape[2]%k.shape[2]==0
        && (q.shape[3]==32 || q.shape[3]==64 || q.shape[3]==128 || q.shape[3]==256 || q.shape[3]==512)
        && q.shape[0]*q.shape[2]*q.shape[3]/2 <= target.memory().sram_depth_rows
        && target.throughput().mxms_per_hemisphere==1
        && target.throughput().mxm_weight_buffers>=2
        && target.supports_mxm_weight_activation_overlap();
}
