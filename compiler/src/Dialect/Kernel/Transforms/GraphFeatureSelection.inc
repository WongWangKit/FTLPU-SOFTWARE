#include "GraphPatternMatcher.inc"

struct SavedGraphChoices {
  mlir::ModuleOp plan;

  bool requested(llvm::StringRef name) const {
    return !plan || plan->hasAttr(name);
  }
  bool select(llvm::StringRef name,bool eligible,const char *error) const {
    if(!plan)return eligible;
    auto attr=plan->getAttr(name);
    if(!attr)return false;
    if(!eligible || !llvm::isa<mlir::UnitAttr>(attr))throw std::runtime_error(error);
    return true;
  }
  void verify(llvm::StringRef name,bool expected,const char *error) const {
    if(select(name,expected,error)!=expected)throw std::runtime_error(error);
  }
};
