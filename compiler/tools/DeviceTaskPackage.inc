// Make the placed SRAM ranges live across each compiler-selected task drain
// explicit model values. These views are consumed through DeviceAlias only.
static void writeDeviceTaskPackage(const std::filesystem::path& dir,const std::filesystem::path& inputs,
                                    const std::map<uint64_t,std::string>& cuts,size_t count) {
    namespace rt=ftlpu::software::runtime;
    using namespace llvm;
    auto file=MemoryBuffer::getFile((inputs.parent_path()/"graph_plan.json").string());
    if (!file) throw std::runtime_error("missing physical graph plan for task package");
    auto json=json::parse((*file)->getBuffer());
    if (!json) throw std::runtime_error(toString(json.takeError()));
    auto *graph=json->getAsObject();
    const auto *nodes=graph?graph->getArray("nodes"):nullptr;
    const auto *memory=graph?graph->getArray("memory_resource_allocations"):nullptr;
    if (!nodes || !memory) throw std::runtime_error("missing graph allocation lifetimes");
    std::ifstream listing(inputs);
    std::vector<std::string> paths;
    for (std::string line;std::getline(listing,line);) {
        if (!line.empty() && line.back()=='\r') line.pop_back();
        if (!line.empty()) paths.push_back(std::move(line));
    }
    rt::ModelPackage package;
    package.model_name="device_tasks";
    package.architecture="native_icu";
    std::set<std::string> tensors;
    for (size_t i=0;i<count;++i) {
        auto name="task"+std::to_string(i);
        auto p=rt::read_binary_program(dir/(name+".ftlpu"));
        rt::ModelInvocation invocation;
        invocation.name=name;
        invocation.executable_index=i;
        std::set<uint32_t> pages;
        for (const auto& use:p.weight_page_uses) pages.insert(use.binding_index);
        for (const auto& b:p.bindings) {
            const auto value="input"+std::to_string(b.index);
            if (b.access==rt::BindingAccess::Input && b.paged_weight && pages.contains(b.index)) {
                if (tensors.insert(value).second) {
                    auto path=paths.at(b.index);
                    auto sep=path.find('\t');
                    std::ifstream src(path.substr(0,sep),std::ios::binary);
                    if (!src) throw std::runtime_error("cannot read weight "+path);
                    std::vector<uint8_t> data(b.byte_size);
                    if (!src.read(reinterpret_cast<char*>(data.data()),data.size()) || src.peek()!=EOF)
                        throw std::runtime_error("incorrect byte size for "+value);
                    rt::ModelTensor tensor{value,b.element_type,b.shape,std::move(data)};
                    if (sep!=path.npos) {
                        tensor.encoding=rt::ModelTensorEncoding::SymmetricPerTensorI8;
                        tensor.scales={std::stof(path.substr(sep+1))};
                    }
                    package.tensors.push_back(std::move(tensor));
                }
                invocation.inputs.push_back({b.index,value});
            } else if (!i && b.access==rt::BindingAccess::Input && !b.paged_weight) {
                package.values.push_back({value,b.element_type,b.shape,true,false});
                invocation.inputs.push_back({b.index,value});
            } else if (i+1==count && b.access==rt::BindingAccess::Output) {
                const auto result="output"+std::to_string(b.index);
                package.values.push_back({result,b.element_type,b.shape,false,true});
                invocation.outputs.push_back({b.index,result});
            }
            if (i && b.initializer!=rt::BindingInitializer::None)
                throw std::runtime_error("cross-task initializer needs an explicit lifetime");
        }
        package.executables.push_back({name,std::move(p)});
        package.invocations.push_back(std::move(invocation));
    }
    std::map<std::string,int64_t> nodeIds;
    for (const auto& value:*nodes) {
        auto *n=value.getAsObject();
        if (!n || !n->getString("name") || !n->getInteger("node")) throw std::runtime_error("invalid graph node");
        nodeIds.emplace(n->getString("name")->str(),*n->getInteger("node"));
    }
    std::vector<uint32_t> nextIndex(count);
    for (size_t i=0;i<count;++i)
        for (const auto& b:package.executables[i].program.bindings)
            nextIndex[i]=std::max(nextIndex[i],b.index+1);
    size_t index=0;
    for (const auto& [cycle,tile]:cuts) {
        const auto cut=nodeIds.at(tile);
        auto& p=package.executables[index].program;
        auto& q=package.executables[index+1].program;
        for (const auto& value:*memory) {
            const auto& a=*value.getAsObject();
            if (a.getInteger("live_start").value()>cut || a.getInteger("live_end_exclusive").value()<=cut+1)
                continue;
            const auto side=a.getString("side").value();
            auto mask=side=="both"?3:side=="east"?1:side=="west"?2:0;
            if (!mask) throw std::runtime_error("invalid live buffer hemisphere");
            for (const auto& bank:*a.getArray("banks")) for (const auto& slice:*a.getArray("slices")) {
                rt::BinaryBinding b;
                b.base_row=a.getInteger("base_row").value();
                b.instruction_count=a.getInteger("rows").value();
                b.address_stride=1;
                b.hemisphere_mask=mask;
                b.bank=bank.getAsInteger().value();
                b.slices={static_cast<uint16_t>(slice.getAsInteger().value())};
                b.element_type=rt::BindingElementType::I8;
                b.layout=rt::BindingLayout::Vector;
                b.byte_size=b.instruction_count*p.hardware.bytes_per_word;
                b.shape={b.byte_size};
                b.name="edge"+std::to_string(index)+"."+a.getString("name")->str()+"."+
                    std::to_string(b.bank)+"."+std::to_string(b.slices.front());
                package.values.push_back({b.name,b.element_type,b.shape,false,false});
                b.role="activation";
                b.index=nextIndex[index]++;
                b.access=rt::BindingAccess::Output;
                b.ready_cycle=p.max_cycle;
                p.bindings.push_back(b);
                package.invocations[index].outputs.push_back({b.index,b.name});
                b.access=rt::BindingAccess::Input;
                b.index=nextIndex[index+1]++;
                b.ready_cycle=0;
                q.bindings.push_back(b);
                package.invocations[index+1].inputs.push_back({b.index,b.name});
            }
        }
        ++index;
    }
    rt::write_model_package(package,dir/"model.ftlpum");
}
