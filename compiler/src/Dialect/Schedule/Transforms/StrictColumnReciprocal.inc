// Lower an ordered FP32 reciprocal correction with a fresh denominator
// read. The incoming denominator and the RCP result must meet without
// any programmable SR delay. Do not fold the two correction operations.
#ifdef FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL
    } else if(ops.size()==5 && first.getKind()=="reciprocal") {
        if(binary || reduce || count!=1 || !lhs.both ||
           !x.getElementType().isF32() || z!=x)
            return first.emitError("invalid NVX2 denominator geometry");
        const char *kinds[]={"reciprocal","multiply","multiply","add","multiply"};
        for(unsigned i=0;i<ops.size();++i) {
            auto step=ops[i];
            if(step.getKind()!=kinds[i] || step.getReduce() || step.getLhs()!=prior ||
               step.getResult().getType()!=x ||
               ((i==2 || i==3) && !step.getUseImmediate()) ||
               (i==1 && (step.getUseImmediate() || step.getRhs()!=first.getLhs())) ||
               (i==4 && (step.getUseImmediate() || step.getRhs()!=first.getResult())))
                return step.emitError("invalid NVX2 reciprocal correction");
            prior=step.getResult();
        }
        mirrorNormInput=true;
        ports.push_back(lhs);
        types.push_back(x);
        auto mul=ops[2], add=ops[3];
        const Input second{S::Stream,streamPair(1),F::Fp32};
        auto seed=chain.step(col++,Op::Special0,a,{},F::Fp32,1);
        auto product=chain.step(col++,Op::Multiply,seed,second);
        auto negative=chain.step(col++,Op::Multiply,product,
            chain.constant(mul.getImmediate().convertToFloat()));
        auto correction=chain.step(col++,Op::Add,negative,
            chain.constant(add.getImmediate().convertToFloat()));
        // Two multiplier retirement cycles on the correction branch
        // require two real FP32 stages on the other branch. A bypass
        // has no extra cycle and cannot align the inputs here.
        const Input one=chain.constant(1.f);
        auto aligned=chain.step(col++,Op::Multiply,seed,one);
        aligned=chain.step(col++,Op::Multiply,aligned,one);
        value=chain.step(col++,Op::Multiply,correction,aligned);
#endif
