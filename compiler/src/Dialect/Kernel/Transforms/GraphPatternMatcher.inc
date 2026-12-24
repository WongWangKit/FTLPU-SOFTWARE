// These matchers operate on a complete public Kernel function. A match
// selects layouts and scheduling only. Arithmetic stays in the shared
// projection, normalization, rotary, FIFO and pointwise lowerings.
struct GraphPatternMatcher {
  const Planner &planner;
  const fc::target::LPUTargetModel &target;

  static bool allowsPlanarIngress(mlir::func::FuncOp fn) {
    auto module=fn->getParentOfType<mlir::ModuleOp>();
    auto spill=fn->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_bf16_spill");
    if(!spill)spill=module->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_bf16_spill");
    auto legacy=module->getAttrOfType<mlir::BoolAttr>("ftlpu.norm_distributed16");
    return (!spill || spill.getValue()) && (!legacy || !legacy.getValue());
  }

  // Infer explicit RNE for a complete BF16 gated graph. A split may be
  // represented by ordinary views of a shared block-scaled projection.
  // Do not opt other mixed graphs into an image-wide arithmetic policy.
  bool matchesGatedProjection(mlir::func::FuncOp function) const {
    const auto word=target.memory().bytes_per_word;
    if(word<=32 || word!=target.throughput().mxm_rows ||
       target.streams().streams_per_direction<28) return false;
    if(!allowsPlanarIngress(function))return false;
    bool product=false;
    for(auto &op:function.front()) {
      if(llvm::isa<fc::kernel::ReshapeOp,fc::kernel::TransposeOp,
                   fc::kernel::SliceRowsOp,mlir::func::ReturnOp>(op)) continue;
      if(auto mm=llvm::dyn_cast<fc::kernel::MatmulOp>(op)) {
        if(!mm->hasAttr("rhs_block_scales") ||
           !mm.getLhs().getType().getElementType().isBF16() ||
           !mm.getRhs().getType().getElementType().isInteger(8) ||
           !mm.getResult().getType().getElementType().isF32()) return false;
        continue;
      }
      auto alu=llvm::dyn_cast<fc::kernel::VectorAluOp>(op);
      if(!alu || alu.getReduce() || !alu.getResult().getType().getElementType().isBF16() ||
         alu.getResult().getType().getRank()!=2) return false;
      if(alu.getKind()=="cast" && alu.getUseImmediate() &&
         alu.getLhs().getDefiningOp<fc::kernel::MatmulOp>()) continue;
      if(alu.getLhs().getType()!=alu.getResult().getType()) return false;
      if(alu.getKind()=="silu" && alu.getUseImmediate()) continue;
      if(alu.getKind()!="multiply" || alu.getUseImmediate() ||
         alu.getRhs().getType()!=alu.getLhs().getType() ||
         !alu->hasAttr("ftlpu.vector_require_fp32")) return false;
      auto active=alu.getLhs().getDefiningOp<fc::kernel::VectorAluOp>();
      if(!active || active.getKind()!="silu") return false;
      product=true;
    }
    return product;
  }

  bool matchesBiasedAttention(mlir::func::FuncOp fn,bool striped=false) const {
    const I word=target.memory().bytes_per_word;
    if(word<=32 || word!=target.throughput().mxm_rows ||
       target.streams().streams_per_direction<28 || !planner.supportsPlanarRmsNorm() ||
       fn.getNumResults()!=1 || fn.getNumArguments()==0 ||
       fn.getResultTypes()[0]!=fn.getArgument(0).getType())return false;
    auto hidden=llvm::dyn_cast<mlir::RankedTensorType>(fn.getArgument(0).getType());
    if(!hidden || hidden.getRank()!=2 || !hidden.getElementType().isBF16() ||
       hidden.getDimSize(0)<=1 ||
       (striped ? (hidden.getDimSize(0)<=word || hidden.getDimSize(0)%word==1 ||
                   hidden.getDimSize(0)>target.memory().words_per_bank || hidden.getDimSize(1)<word)
                : hidden.getDimSize(0)>=word))return false;
    I norms=0,rotations=0,attention=0,projections=0,biases=0,adds=0,gates=0;
    for(auto &op:fn.front()) {
      if(llvm::isa<fc::kernel::ReshapeOp,fc::kernel::TransposeOp,
                   fc::kernel::SliceRowsOp,mlir::func::ReturnOp>(op))continue;
      if(auto norm=llvm::dyn_cast<fc::kernel::RmsNormOp>(op)) {
        if(!norm.getResult().getType().getElementType().isBF16() ||
           norm.getResult().getType()!=norm.getInput().getType() ||
           !norm.getWeight().getType().getElementType().isF32() ||
           !llvm::isa<mlir::BlockArgument>(norm.getWeight()))return false;
        ++norms;
      } else if(auto mm=llvm::dyn_cast<fc::kernel::MatmulOp>(op)) {
        if(!mm.getRhs().getType().getElementType().isInteger(8) ||
           !llvm::isa<mlir::BlockArgument>(mm.getRhs()) || !op.hasAttr("rhs_block_scales") ||
           !op.getResult(0).hasOneUse() || !llvm::isa<fc::kernel::BiasAddOp>(*op.getResult(0).getUsers().begin()))return false;
        ++projections;
      } else if(llvm::isa<fc::kernel::BiasAddOp>(op)) {
        if(!op.getOperand(0).getDefiningOp<fc::kernel::MatmulOp>() ||
           !llvm::isa<mlir::BlockArgument>(op.getOperand(1)) ||
           !llvm::cast<mlir::RankedTensorType>(op.getResult(0).getType()).getElementType().isBF16())return false;
        ++biases;
      } else if(auto rope=llvm::dyn_cast<fc::kernel::MultiAxisRopeOp>(op)) {
        auto view=rope.getInput().getDefiningOp<fc::kernel::ReshapeOp>();
        if(!view || !view->getOperand(0).getDefiningOp<fc::kernel::RmsNormOp>() ||
           !llvm::isa<mlir::BlockArgument>(rope.getPositions()) || !op.getResult(0).hasOneUse())return false;
        ++rotations;
      } else if(auto f=llvm::dyn_cast<fc::kernel::FlashAttentionOp>(op)) {
        auto precision=op.getAttrOfType<mlir::StringAttr>("operand_precision");
        auto ty=f.getQuery().getType();
        if(!precision || precision.getValue()!="bf16_qkp" || f.getCausal() || f.getQueryPosition()!=0 ||
           !ty.getElementType().isBF16() || ty.getRank()!=4 || ty.getDimSize(0)!=1 ||
           ty.getDimSize(1)!=hidden.getDimSize(0) || ty.getDimSize(2)<=1 ||
           ty.getDimSize(3)<=0 || ty.getDimSize(3)>=word || (striped && word%ty.getDimSize(3)) ||
           ty.getDimSize(2)*ty.getDimSize(3)!=hidden.getDimSize(1) ||
           f.getKey().getType()!=ty || f.getValue().getType()!=ty || op.getResult(0).getType()!=ty)return false;
        auto q=f.getQuery().getDefiningOp<fc::kernel::ReshapeOp>();
        auto k=f.getKey().getDefiningOp<fc::kernel::ReshapeOp>();
        auto v=f.getValue().getDefiningOp<fc::kernel::ReshapeOp>();
        if(!q || !k || !v || q==k || !f.getQuery().hasOneUse() || !f.getKey().hasOneUse() ||
           !q->getOperand(0).getDefiningOp<fc::kernel::MultiAxisRopeOp>() ||
           !k->getOperand(0).getDefiningOp<fc::kernel::MultiAxisRopeOp>() ||
           !v->getOperand(0).getDefiningOp<fc::kernel::BiasAddOp>())return false;
        // A biased Q/K/V triple must consume the same normalized hidden
        // state. Only its two private head norms can feed the rotations.
        auto qRope=q->getOperand(0).getDefiningOp<fc::kernel::MultiAxisRopeOp>();
        auto kRope=k->getOperand(0).getDefiningOp<fc::kernel::MultiAxisRopeOp>();
        if(qRope==kRope || qRope.getPositions()!=kRope.getPositions() ||
           !f.getValue().hasOneUse() || !op.getResult(0).hasOneUse())return false;
        auto projection=[&](mlir::Value value) -> mlir::Operation * {
          auto b=value.getDefiningOp<fc::kernel::BiasAddOp>();
          if(!b || !value.hasOneUse() || value.getType()!=hidden)return nullptr;
          auto mm=b->getOperand(0).getDefiningOp<fc::kernel::MatmulOp>();
          return mm?mm.getOperation():nullptr;
        };
        auto headProjection=[&](fc::kernel::MultiAxisRopeOp rope) -> mlir::Operation * {
          auto view=rope.getInput().getDefiningOp<fc::kernel::ReshapeOp>();
          if(!view || !rope.getInput().hasOneUse())return nullptr;
          auto norm=view->getOperand(0).getDefiningOp<fc::kernel::RmsNormOp>();
          if(!norm || !norm.getResult().hasOneUse() || !norm.getInput().hasOneUse())return nullptr;
          auto rows=norm.getInput().getDefiningOp<fc::kernel::ReshapeOp>();
          auto shape=norm.getResult().getType();
          if(!rows || shape.getRank()!=2 || shape.getDimSize(1)!=ty.getDimSize(3) ||
             shape.getDimSize(0)!=ty.getDimSize(1)*ty.getDimSize(2))return nullptr;
          return projection(rows->getOperand(0));
        };
        auto *qm=headProjection(qRope), *km=headProjection(kRope), *vm=projection(v->getOperand(0));
        if(!qm || !km || !vm || qm==km || qm==vm || km==vm)return false;
        auto shared=qm->getOperand(0);
        auto inputNorm=shared.getDefiningOp<fc::kernel::RmsNormOp>();
        if(!inputNorm || inputNorm.getInput()!=fn.getArgument(0) ||
           shared!=km->getOperand(0) || shared!=vm->getOperand(0))return false;
        ++attention;
      } else if(auto alu=llvm::dyn_cast<fc::kernel::VectorAluOp>(op)) {
        if(!alu.getResult().getType().getElementType().isBF16() || alu.getReduce())return false;
        if(alu.getKind()=="silu" && alu.getUseImmediate())++gates;
        else if(alu.getUseImmediate() || !op.hasAttr("ftlpu.vector_require_fp32") ||
                (alu.getKind()!="add" && alu.getKind()!="multiply"))return false;
        else if(alu.getKind()=="add")++adds;
      } else return false;
    }
    return attention==1 && rotations==2 && norms==4 && projections==6 && biases==6 && adds==2 && gates==1;
  }

  bool canUseResidentHeadRotary(mlir::func::FuncOp fn,I &residentProjectionWidth) const {
    const I word=target.memory().bytes_per_word;
    if(!allowsPlanarIngress(fn))return false;
    if(!planner.supportsPlanarRmsNorm() || word<=32 || word!=target.throughput().mxm_rows ||
       word>target.memory().words_per_bank || word>target.memory().sram_depth_rows ||
       word>1023)return false;
    I projected=0;
    std::set<mlir::Operation*> covered;
    // Every projected head path must preserve its own cast and view.
    // Recognize the same W8 boundary for Q, K and a projected V.
    auto projection=[&](fc::kernel::ReshapeOp rows,I tokens,I width)->mlir::Value {
      if(!rows || !rows->getResult(0).hasOneUse())return {};
      auto cast=rows->getOperand(0).getDefiningOp<fc::kernel::VectorAluOp>();
      if(!cast || cast.getKind()!="cast" || !cast.getUseImmediate() || cast.getReduce() ||
         cast.getLhs()!=cast.getRhs() || !cast.getResult().hasOneUse() ||
         !cast.getResult().getType().getElementType().isBF16())return {};
      auto mm=cast.getLhs().getDefiningOp<fc::kernel::MatmulOp>();
      if(!mm || !mm->hasAttr("rhs_block_scales") ||
         !llvm::isa<mlir::BlockArgument>(mm.getLhs()) ||
         !llvm::isa<mlir::BlockArgument>(mm.getRhs()) ||
         !mm.getLhs().getType().getElementType().isBF16() ||
         !mm.getRhs().getType().getElementType().isInteger(8) ||
         !mm.getResult().getType().getElementType().isF32())return {};
      for(auto *user:mm.getResult().getUsers())if(user!=cast.getOperation())return {};
      const auto matrix=mm.getResult().getType().getShape();
      if(matrix.size()!=2 || matrix[0]!=tokens || matrix[1]!=width ||
         width<=0 || (projected && projected!=width))return {};
      projected=width;
      covered.insert({rows.getOperation(),cast.getOperation(),mm.getOperation()});
      return mm.getLhs();
    };
    std::map<mlir::Operation*,mlir::Value> hidden;
    for(auto norm:fn.getOps<fc::kernel::RmsNormOp>()) {
      if(!llvm::isa<mlir::BlockArgument>(norm.getWeight()) ||
         !norm.getInput().getType().getElementType().isBF16() ||
         !norm.getWeight().getType().getElementType().isF32() ||
         !norm.getResult().getType().getElementType().isF32() ||
         !norm.getResult().hasOneUse())return false;
      const auto shape=norm.getInput().getType().getShape();
      const float eps=norm.getEpsilon().convertToFloat();
      if(shape.size()!=2 || shape[0]<=0 || shape[1]<=0 || shape[1]>=word ||
         !std::isfinite(eps) || eps<=0.f)return false;
      auto view=llvm::dyn_cast<fc::kernel::ReshapeOp>(*norm.getResult().getUsers().begin());
      if(!view || !view->getResult(0).hasOneUse())return false;
      auto rope=llvm::dyn_cast<fc::kernel::MultiAxisRopeOp>(*view->getResult(0).getUsers().begin());
      if(!rope || rope.getInput()!=view->getResult(0) ||
         !llvm::isa<mlir::BlockArgument>(rope.getPositions()))return false;
      const auto dims=rope.getInput().getType().getShape();
      if(dims.size()!=3 || dims[2]!=shape[1])return false;
      covered.insert({norm.getOperation(),view.getOperation(),rope.getOperation()});
      if(llvm::isa<mlir::BlockArgument>(norm.getInput())) {
        if(dims[0]!=shape[0] || dims[1]!=1)return false;
        continue;
      }
      // Follow the only BF16 boundary back through the row view. The
      // immediate cast names its input twice, but must be its only user.
      auto rows=norm.getInput().getDefiningOp<fc::kernel::ReshapeOp>();
      if(!rows || !norm.getInput().hasOneUse() || dims[0]<=0 || dims[0]>word ||
         dims[1]<=1 || shape[0]%dims[1] || shape[0]/dims[1]!=dims[0])return false;
      auto source=projection(rows,dims[0],dims[1]*dims[2]);
      if(!source)return false;
      hidden.emplace(rope.getOperation(),source);
    }
    // The single-head path accepts external Q/K/V and may expose both
    // rotations. For projected heads, verify the entire path to the output.
    // A standalone Q/K pair may also expose the matching, unmodified V
    // projection. Only the row view is accepted, using the identical input.
    auto *ret=fn.front().getTerminator();
    if(fn->hasAttr("ftlpu.experimental_vxm_qk_products") && ret->getNumOperands()==3) {
      auto *q=ret->getOperand(0).getDefiningOp();
      auto *k=ret->getOperand(1).getDefiningOp();
      auto rows=ret->getOperand(2).getDefiningOp<fc::kernel::ReshapeOp>();
      if(!projected || !rows || hidden.size()!=2 || q==k || !hidden.count(q) ||
         !hidden.count(k) || hidden.at(q)!=hidden.at(k) ||
         ret->getOperand(0).getType()!=ret->getOperand(1).getType())return false;
      auto ty=llvm::cast<mlir::RankedTensorType>(ret->getOperand(0).getType());
      if(ty.getDimSize(0)!=word || ret->getOperand(2).getType()!=mlir::RankedTensorType::get(
          {word*ty.getDimSize(1),ty.getDimSize(2)},ty.getElementType()) ||
          projection(rows,word,projected)!=hidden.at(q))return false;
    }
    bool joint=false;
    for(auto flash:fn.getOps<fc::kernel::FlashAttentionOp>()) {
      auto precision=flash->getAttrOfType<mlir::StringAttr>("operand_precision");
      const auto type=flash.getQuery().getType();
      if(joint || !precision || precision.getValue()!="bf16_qkp" ||
         flash.getCausal() || flash.getQueryPosition()!=0 ||
         !type.getElementType().isBF16() || type.getRank()!=4 ||
         type.getDimSize(0)!=1 || type.getDimSize(1)<=0 ||
         (projected && type.getDimSize(1)!=word) ||
         type.getDimSize(2)<=0 || type.getDimSize(3)<=0 || type.getDimSize(3)>=word ||
         flash.getKey().getType()!=type || flash.getValue().getType()!=type ||
         flash->getResult(0).getType()!=type)return false;
      auto rotaryView=[&](mlir::Value input) -> mlir::Operation* {
        auto batch=input.getDefiningOp<fc::kernel::ReshapeOp>();
        if(!batch || !input.hasOneUse())return nullptr;
        auto rope=batch->getOperand(0).getDefiningOp<fc::kernel::MultiAxisRopeOp>();
        if(!rope || !covered.count(rope.getOperation()) ||
           rope->getResult(0).getType()!=mlir::RankedTensorType::get(
               type.getShape().drop_front(),type.getElementType()))return nullptr;
        covered.insert(batch.getOperation());
        return rope.getOperation();
      };
      auto *q=rotaryView(flash.getQuery());
      auto *k=rotaryView(flash.getKey());
      if(!q || !k || q==k)return false;
      const I heads=type.getDimSize(2),width=type.getDimSize(3);
      if(!projected) {
        if(heads!=1 || !llvm::isa<mlir::BlockArgument>(flash.getValue()))return false;
      } else {
        // A complete, noncausal projected attention block. Only shape
        // views may separate Q/K/V, Flash and its output projection.
        if(heads<=1 || projected!=heads*width || hidden.size()!=2 ||
           !hidden.count(q) || !hidden.count(k) || hidden.at(q)!=hidden.at(k) ||
           !q->getResult(0).hasOneUse() || !k->getResult(0).hasOneUse() ||
           !flash.getValue().hasOneUse() || !flash->getResult(0).hasOneUse())return false;
        auto v=flash.getValue().getDefiningOp<fc::kernel::ReshapeOp>();
        if(!v || v->getOperand(0).getType()!=mlir::RankedTensorType::get(
            {word*heads,width},type.getElementType()))return false;
        auto rows=v->getOperand(0).getDefiningOp<fc::kernel::ReshapeOp>();
        if(projection(rows,word,projected)!=hidden.at(q))return false;
        auto join=llvm::dyn_cast<fc::kernel::ReshapeOp>(*flash->getResult(0).getUsers().begin());
        if(!join || !join->getResult(0).hasOneUse() ||
           join->getResult(0).getType()!=mlir::RankedTensorType::get(
              {word,projected},type.getElementType()))return false;
        auto out=llvm::dyn_cast<fc::kernel::MatmulOp>(*join->getResult(0).getUsers().begin());
        if(!out || out.getLhs()!=join->getResult(0) || !out->hasAttr("rhs_block_scales") ||
           !llvm::isa<mlir::BlockArgument>(out.getRhs()) ||
           !out.getRhs().getType().getElementType().isInteger(8) ||
           !out.getResult().getType().getElementType().isF32() ||
           out.getResult().getType().getShape()!=llvm::cast<mlir::RankedTensorType>(
              hidden.at(q).getType()).getShape())return false;
        auto *terminator=fn.front().getTerminator();
        if(terminator->getNumOperands()!=1 || terminator->getOperand(0)!=out.getResult())return false;
        covered.insert({v.getOperation(),join.getOperation(),out.getOperation()});
      }
      joint=true;
      covered.insert(flash.getOperation());
    }
    for(auto &op:fn.front())
      if(!llvm::isa<mlir::func::ReturnOp>(op) && !covered.count(&op))return false;
    residentProjectionWidth=projected;
    return !covered.empty();
  }

  bool canUseResidentHc(mlir::func::FuncOp fn) const {
    const I word=target.memory().bytes_per_word;
    if(word<32 || word%32)return false;
    bool found=false;
    for(auto &op:fn.front()) {
      if(llvm::isa<fc::kernel::TransposeOp,fc::kernel::ReshapeOp,mlir::func::ReturnOp>(op))
        continue;
      if(!llvm::isa<fc::kernel::HcMixesOp,fc::kernel::HcPreOp,fc::kernel::HcPostOp>(op))
        return false;
      const auto shape=llvm::cast<mlir::RankedTensorType>(op.getOperand(0).getType()).getShape();
      // Pre and post pad their independent token lanes to a full group.
      // Mixes has a separate projection and reduction contract.
      if(shape.empty() || shape[0]<=0)return false;
      if(llvm::isa<fc::kernel::HcMixesOp>(op) &&
         (shape[0]%32 || !planner.supportsResidentColumns(32) || shape.size()!=3 || shape[1]*shape[2]%64))
        return false;
      found=true;
    }
    return found;
  }

  bool canUnpackNormalizedVideo(mlir::func::FuncOp fn) const {
    const I word=target.memory().bytes_per_word;
    if (word<=32 || word%64 || word!=target.throughput().mxm_rows ||
        word>target.memory().words_per_bank || target.memory().hemispheres!=2 ||
        target.streams().streams_per_direction<18 || fn.getNumArguments()!=5 ||
        !llvm::hasSingleElement(fn.getBody()) || fn.front().getOperations().size()!=6) return false;
    auto it=fn.front().begin();
    auto rows=llvm::dyn_cast<fc::kernel::SliceRowsOp>(*it++);
    auto norm=llvm::dyn_cast<fc::kernel::LayerNormOp>(*it++);
    auto mm=llvm::dyn_cast<fc::kernel::MatmulOp>(*it++);
    auto bias=llvm::dyn_cast<fc::kernel::BiasAddOp>(*it++);
    auto unpack=llvm::dyn_cast<fc::kernel::VideoPatchesOp>(*it++);
    auto ret=llvm::dyn_cast<mlir::func::ReturnOp>(*it);
    if (!rows || !norm || !mm || !bias || !unpack || !ret || ret->getNumOperands()!=1 ||
        norm.getInput()!=rows->getResult(0) || mm.getLhs()!=norm->getResult(0) ||
        bias.getInput()!=mm.getResult() || unpack.getInput()!=bias.getResult() ||
        ret->getOperand(0)!=unpack.getResult() || !unpack.getUnpack() ||
        !unpack->hasAttr("ftlpu.channel_first_patch")) return false;
    for (auto arg:fn.getArguments()) if (!arg.hasOneUse()) return false;
    for (auto &op:fn.front())
      for (auto result:op.getResults()) if (!result.hasOneUse()) return false;
    const auto input=rows.getInput().getType();
    const auto x=norm.getInput().getType(), w=mm.getRhs().getType();
    const auto acc=mm.getResult().getType(), y=bias.getResult().getType();
    const auto video=unpack.getResult().getType();
    const auto eps=norm.getEpsilon().convertToFloat();
    const I m=mm.getM(),k=mm.getK(),n=mm.getN(),offset=rows.getOffset();
    if (m<=1 || m>target.memory().words_per_bank || m%word==1 || k<=word || n<=word ||
        !std::isfinite(eps) || eps<=0 || !input.hasStaticShape() || input.getRank()!=2 ||
        !input.getElementType().isBF16() || input.getDimSize(1)!=k ||
        offset<0 || offset>input.getDimSize(0)-m ||
        x.getShape()!=llvm::ArrayRef<I>({m,k}) || !x.getElementType().isBF16() ||
        mm.getLhs().getType()!=x || norm.getGain().getType().getShape()!=llvm::ArrayRef<I>({k}) ||
        !norm.getGain().getType().getElementType().isF32() ||
        norm.getShift().getType()!=norm.getGain().getType()) return false;
    const auto scales=mm->getAttrOfType<mlir::DenseF32ArrayAttr>("rhs_block_scales");
    if (mm.getUnit()!="MXM" || mm.getRhsScale().convertToDouble()!=1.0 ||
        mm->hasAttr("linear_tiling") || mm->hasAttr("mxm_precision") || !scales ||
        I(scales.size())!=(1+(k-1)/word)*(1+(n-1)/word) ||
        llvm::any_of(scales.asArrayRef(),[](float v){return !std::isfinite(v) || v<=0;}) ||
        w.getShape()!=llvm::ArrayRef<I>({k,n}) || !w.getElementType().isInteger(8) ||
        acc.getShape()!=llvm::ArrayRef<I>({m,n}) || !acc.getElementType().isF32() ||
        bias.getBias().getType().getShape()!=llvm::ArrayRef<I>({n}) ||
        !bias.getBias().getType().getElementType().isBF16() ||
        y.getShape()!=acc.getShape() || !y.getElementType().isBF16()) return false;
    const auto grid=unpack.getGrid(),patch=unpack.getPatch();
    if (grid.size()!=3 || patch.size()!=3 || !video.getElementType().isBF16() ||
        video.getRank()!=4 || video.getDimSize(0)<=0) return false;
    I tokens=m,features=n;
    for (I axis=0;axis<3;++axis) {
      const I g=grid[axis],p=patch[axis],size=video.getDimSize(axis+1);
      if (g<=0 || p<=0 || size<=0 || tokens%g || features%p || size%p || size/p!=g) return false;
      tokens/=g;
      features/=p;
    }
    return tokens==1 && features==video.getDimSize(0) && word%patch[2]==0;
  }

  // Tokens can span FIFO captures. The projection K dimension fits one word.
  bool canPackShortVideo(mlir::func::FuncOp fn) const {
    const I word=target.memory().bytes_per_word;
    const bool moments=fn.getNumArguments()==3 && fn.front().getOperations().size()==5;
    const bool sequence=fn.getNumArguments()==6 && fn.front().getOperations().size()==7;
    if (word<=32 || word%64 || word!=target.throughput().mxm_rows ||
        target.streams().streams_per_direction<18 || target.memory().hemispheres!=2 ||
        (!moments && !sequence)) return false;
    auto it=fn.front().begin();
    auto pack=llvm::dyn_cast<fc::kernel::VideoPatchesOp>(*it++);
    auto a=llvm::dyn_cast<fc::kernel::MatmulOp>(*it++);
    auto b=llvm::dyn_cast<fc::kernel::BiasAddOp>(*it++);
    if (!pack || !a || !b || pack.getUnpack() || pack->hasAttr("ftlpu.channel_first_patch") ||
        pack.getPatch().size()!=3 || llvm::any_of(pack.getPatch(),[](I p){return p!=1;}) ||
        pack.getGrid().size()!=3 || pack.getInput().getType().getRank()!=4 ||
        !pack.getInput().getType().getElementType().isBF16() ||
        pack.getInput().getType().getShape().drop_front()!=pack.getGrid()) return false;
    for (auto arg:fn.getArguments()) if (!arg.hasOneUse()) return false;
    const auto packed=pack.getResult().getType();
    if (packed.getRank()!=2 || !packed.getElementType().isBF16() ||
        !pack.getInput().getType().hasStaticShape()) return false;
    const I m=packed.getDimSize(0),k=packed.getDimSize(1);
    // The bias drain retains a full token column in one bank. A one-row
    // remainder cannot use the existing short-M activation gather contract.
    if (m<=1 || m>target.memory().words_per_bank || m%word==1 ||
        k<1 || k>=word || pack.getInput().getType().getDimSize(0)!=k ||
        llvm::any_of(pack.getGrid(),[](I p){return p<=0;}) ||
        pack.getInput().getType().getNumElements()!=m*k) return false;
    const auto linear=[&](fc::kernel::MatmulOp mm,fc::kernel::BiasAddOp bias,mlir::Value x,I n) {
      auto scales=mm->getAttrOfType<mlir::DenseF32ArrayAttr>("rhs_block_scales");
      auto w=mm.getRhs().getType(), acc=mm.getResult().getType(), y=bias.getResult().getType();
      auto v=bias.getBias().getType();
      return mm.getLhs()==x && bias.getInput()==mm.getResult() &&
          llvm::isa<mlir::BlockArgument>(mm.getRhs()) && llvm::isa<mlir::BlockArgument>(bias.getBias()) &&
          mm.getUnit()=="MXM" && mm.getRhsScale().convertToDouble()==1.0 &&
          !mm->hasAttr("linear_tiling") && !mm->hasAttr("mxm_precision") &&
          mm.getM()==m && mm.getK()==k && mm.getN()==n && scales && I(scales.size())==1+(n-1)/word &&
          llvm::all_of(scales.asArrayRef(),[](float s){return std::isfinite(s) && s>0;}) &&
          w.getShape()==llvm::ArrayRef<I>({k,n}) && w.getElementType().isInteger(8) &&
          acc.getShape()==llvm::ArrayRef<I>({m,n}) && acc.getElementType().isF32() &&
          v.getShape()==llvm::ArrayRef<I>({n}) && v.getElementType().isBF16() &&
          y.getShape()==acc.getShape() && y.getElementType().isBF16();
    };
    if (moments) {
      auto unpack=llvm::dyn_cast<fc::kernel::VideoPatchesOp>(*it++);
      auto ret=llvm::dyn_cast<mlir::func::ReturnOp>(*it);
      return unpack && ret && ret->getNumOperands()==1 && ret->getOperand(0)==unpack.getResult() &&
          unpack.getUnpack() && !unpack->hasAttr("ftlpu.channel_first_patch") &&
          unpack.getGrid()==pack.getGrid() && unpack.getPatch()==pack.getPatch() &&
          unpack.getInput()==b.getResult() && unpack.getResult().getType()==pack.getInput().getType() &&
          llvm::isa<mlir::BlockArgument>(pack.getInput()) && linear(a,b,pack.getResult(),k);
    }
    auto c=llvm::dyn_cast<fc::kernel::MatmulOp>(*it++);
    auto e=llvm::dyn_cast<fc::kernel::BiasAddOp>(*it++);
    auto write=llvm::dyn_cast<fc::kernel::UpdateRowsOp>(*it++);
    auto ret=llvm::dyn_cast<mlir::func::ReturnOp>(*it);
    if (!c || !e || !write || !ret || ret->getNumOperands()!=1 ||
        ret->getOperand(0)!=write.getResult() || write.getUpdate()!=e.getResult() ||
        write.getOffset()!=0) return false;
    const auto prior=write.getInput().getType();
    if (!llvm::isa<mlir::BlockArgument>(pack.getInput()) || !llvm::isa<mlir::BlockArgument>(write.getInput()) ||
        prior.getRank()!=2 || prior!=write.getResult().getType() || !prior.getElementType().isBF16())
      return false;
    const I n=prior.getDimSize(1),suffix=prior.getDimSize(0)-m;
    return n>word && suffix>0 && suffix<=target.memory().words_per_bank/(1+(n-1)/word) &&
        linear(a,b,pack.getResult(),k) && linear(c,e,b.getResult(),n);
  }
};
