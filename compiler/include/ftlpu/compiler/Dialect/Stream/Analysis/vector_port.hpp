#pragma once
#include "mlir/IR/Builders.h"
#include <stdexcept>
namespace ftlpu::compiler::stream {
// An address is a view of a Plan allocation. Offsets and strides are in MEM
// words. A zero stride broadcasts the same word over a resident frame.
struct VectorPort {
    mlir::DictionaryAttr home;
    int64_t row=0, stride=1, plane=0, width=0;
    explicit operator bool() const { return bool(home); }
    int64_t field(llvm::StringRef name) const {
        auto a=home.getAs<mlir::IntegerAttr>(name);
        if(!a) throw std::runtime_error("incomplete NVX1 placement: "+name.str());
        return a.getInt();
    }
    auto slices() const {return home.getAs<mlir::ArrayAttr>("slices");}
    int64_t bytes() const {return width?width:slices().size();}
    VectorPort at(int64_t offset,int64_t step=1) const {
        auto view=*this;view.row+=offset;view.stride=step;return view;
    }
    int64_t slice(int64_t i) const {
        return llvm::cast<mlir::IntegerAttr>(slices()[plane+i]).getInt();
    }
};


inline mlir::DenseI64ArrayAttr vectorPorts(mlir::Builder &b,int64_t length) {
    return b.getDenseI64ArrayAttr({32,34,length-2,48,50,8+length-2});
}
inline mlir::DictionaryAttr encodeView(mlir::Builder &b,VectorPort p) {
    if(!p)return b.getDictionaryAttr({});
    return b.getDictionaryAttr({b.getNamedAttr("home",p.home),
        b.getNamedAttr("view",b.getDenseI64ArrayAttr({p.row,p.stride,p.plane,p.width}))});
}
inline VectorPort decodeView(mlir::DictionaryAttr a) {
    if(a.empty())return {};
    auto home=a.getAs<mlir::DictionaryAttr>("home");
    auto view=a.getAs<mlir::DenseI64ArrayAttr>("view");
    if(!home || !view || view.size()!=4)throw std::runtime_error("invalid Stream vector port");
    return {home,view[0],view[1],view[2],view[3]};
}
}
