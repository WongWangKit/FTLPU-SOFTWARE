// The variance and the LUT seed must both arrive on the product's issue
// edge. Re-evaluate the same FP32 scale and epsilon from the other copy
// of the sum, using its independent MEM queue. No inter-column delay.
#ifdef FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL
    } else if (ops.size()==8 && llvm::any_of(ops,[](auto step){
                   return step.getKind()=="rsqrt";
               })) {
        if (binary || reduce || count!=1 || !lhs.both || !x.getElementType().isF32() || z!=x)
            return first.emitError("invalid NVX2 RMS factor geometry");
        // Match the SSA edges as well as the opcodes. In particular the
        // first multiply is seed * variance, followed by * seed.
        const char *kinds[]={"multiply","add","rsqrt","multiply",
                             "multiply","multiply","add","multiply"};
        for (unsigned i=0;i<ops.size();++i) {
            auto step=ops[i];
            if (step.getKind()!=kinds[i] || step.getReduce() ||
                step.getLhs()!=prior || step.getResult().getType()!=x)
                return step.emitError("invalid NVX2 RMS factor chain");
            if (i==3 || i==4 || i==7) {
                auto src=ops[i==3 ? 1 : 2];
                if (step.getUseImmediate() || step.getRhs()!=src.getResult())
                    return step.emitError("invalid NVX2 RMS correction input");
            } else if (i!=2 && !step.getUseImmediate()) {
                return step.emitError("expected NVX2 RMS factor constant");
            }
            prior=step.getResult();
        }
        const auto literal=[&](unsigned i) {
            auto step=ops[i];
            return chain.constant(step.getImmediate().convertToFloat());
        };
        mirrorNormInput=true;
        ports.push_back(lhs);
        types.push_back(x);
        const Input mirrorSum{S::Stream,streamPair(1),F::Fp32};
        auto mean=chain.step(col++,Op::Multiply,a,literal(0));
        auto variance=chain.step(col++,Op::Add,mean,literal(1));
        auto seed=chain.step(col++,Op::Special0,variance,{},F::Fp32,2);
        auto meanCopy=chain.step(col++,Op::Multiply,mirrorSum,literal(0));
        // One forward hop to the duplicate multiply and one multiplier
        // retire edge cancel. The MEM sample is exactly issue - 1.
        auto &reload=chain.plan.columns[meanCopy.index];
        reload.issue=vxm_column_result(chain.plan.columns[seed.index])+
                     vxm_column_distance(seed.index,meanCopy.index)-
                     (rtl::vxm_operation_cycles(Op::Multiply)-1);
        auto varianceCopy=chain.step(col++,Op::Add,meanCopy,literal(1));
        auto firstProduct=chain.step(col++,Op::Multiply,seed,varianceCopy);
        // A one-hop bypass cannot align a multiply result with a raw
        // copy of its input. Spend real FP32 multipliers on the shorter
        // arm. Rsqrt returns a normal FP32 seed, zero, infinity or qNaN.
        const auto one=chain.constant(1.f);
        auto alignedSeed=chain.step(col++,Op::Multiply,seed,one);
        auto product=chain.step(col++,Op::Multiply,firstProduct,alignedSeed);
        auto scaled=chain.step(col++,Op::Multiply,product,literal(5));
        auto correction=chain.step(col++,Op::Add,scaled,literal(6));
        alignedSeed=chain.step(col++,Op::Multiply,alignedSeed,one);
        alignedSeed=chain.step(col++,Op::Multiply,alignedSeed,one);
        value=chain.step(col++,Op::Multiply,correction,alignedSeed);
#endif
