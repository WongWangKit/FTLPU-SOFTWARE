// The only payloads in the graph are the real, packed physical inputs.
// Bindings are rebuilt from typed images, never from an external path.
void savePhysicalInputs(mlir::func::FuncOp fn, mlir::DictionaryAttr zero,
                        std::map<I, Static> &returned, std::set<I> &deferred,
                        llvm::json::Array &report) {
  PF f(s.context);
  graphFields(f, false, zero, deferred, report);
  std::map<I, I> results, states;
  std::map<Key, I> ports;
  for (auto &[index, slot] : returned)
    results[index] = slot.index;
  for (auto &[key, slot] : overlapExternalBindings)
    if (slot.index >= 0)
      ports[key] = slot.index;
  for (auto &[index, value] : initialStateBindings)
    states[index] = field(value.getDefiningOp()->getAttrDictionary(), "index");
  f.fields.set("result_inputs", f.pack(results));
  f.fields.set("state_inputs", f.pack(states));
  f.fields.set("port_inputs", f.pack(ports));
  llvm::SmallVector<mlir::Attribute> images;
  for (auto binding : s.function.getOps<fc::schedule::BindingOp>()) {
    PF image(s.context);
    auto &t = inputs.at(binding.getIndex());
    PF::require(binding.getIndex() == images.size(), "binding order");
    image.fields.set("name", binding->getAttr("name"));
    image.fields.set("placement", binding.getPlacement());
    image.fields.set("type", mlir::TypeAttr::get(type(&s.context, t)));
    image.fields.set("argument", image.pack(t.constant));
    image.fields.set("offset", image.pack(t.sourceOffset));
    image.fields.set("contiguous", image.pack(t.sourceContiguous));
    // Preserve a compact, explicit column binding across Stream replay.
    // Keep the field optional for previously exported physical graphs.
    if(!t.sourceContiguous && t.sourceView.size()<=128 &&
       t.sourceView.rfind("/columns@",0)==0)
      image.fields.set("column_view",s.b.getStringAttr(t.sourceView));
    image.fields.set("payload", s.b.getStringAttr(llvm::StringRef(
                                    reinterpret_cast<const char *>(t.data.data()), t.data.size())));
    images.push_back(image.dict());
  }
  PF::require(images.size() == inputs.size(), "missing input images");
  f.fields.set("images", s.b.getArrayAttr(images));
  f.fields.set("version", f.pack(I(1)));
  f.fields.set("target", s.target.to_attribute(&s.context));
  fn->setAttr("ftlpu.physical_graph", f.dict());
}
