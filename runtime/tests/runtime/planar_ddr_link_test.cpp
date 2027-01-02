// Replay layout matching without executing a workload. Addresses are synthetic,
// so no performance or numerical result can be obtained from this test.
#include "ddr_handoff.hpp"
#include "../../src/runtime/stored_ddr_binding.hpp"
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string_view>

using namespace ftlpu::software::runtime;
using namespace ftlpu::software::runtime::test;

namespace {
template<class F>
void reject(const char* name, F fn) {
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    throw std::logic_error(std::string("unexpected success: ")+name);
}

StoredDdrBinding describe(const BinaryProgram& p,const BinaryBinding& out) {
    StoredDdrBinding source;
    source.hardware = p.hardware;
    source.binding = out;
    std::uint64_t address = 0;
    auto piece = [&](const BinaryBinding& b) {
        visit_ddr_binding_words(b,p.hardware,0,[&](auto word,const auto&) {
            StoredDdrBinding::Word key{b.bank,word.hemisphere,word.slice,word.base_row};
            if (!source.words.emplace(key,address).second)
                throw std::logic_error("overlapping output addresses");
            address += p.hardware.bytes_per_word;
        });
    };
    if (out.pieces.empty()) piece(out);
    else for (const auto& b:out.pieces) piece(b);
    return source;
}

void check_negative(const StoredDdrBinding& source, const BinaryBinding& target,
                    const ExecutableHardwareConfig& h,std::uint64_t col) {
    const auto test = [&](auto& s,auto& t,std::uint64_t start) {
        resolve_ddr_input(s,t,h,0,start);
    };
    reject("offset plus column",[&]{resolve_ddr_input(source,target,h,1,col);});
    reject("misaligned",[&]{test(source,target,col+1);});
    reject("out of range",[&]{test(source,target,source.binding.shape[1]);});
    BinaryBinding bad=target;
    bad.shape[0]+=1;
    reject("invalid shape",[&]{test(source,bad,col);});
    bad=target;
    bad.element_type=BindingElementType::I8;
    reject("incompatible type",[&]{test(source,bad,col);});
    auto missing=source;
    missing.words.clear();
    reject("missing DMA store",[&]{test(missing,target,col);});
}

// Recover every logical byte using only the public binding descriptor.
// Neither the packer nor the label visitor supplies expected lane values.
void check_words(const BinaryBinding& b, const ExecutableHardwareConfig& h)
{
    const std::size_t w = h.bytes_per_word;
    const auto rows = b.shape[0], cols = b.shape[1];
    const bool split = b.layout == BindingLayout::Fp16HemispherePairPlanar ||
                       b.layout == BindingLayout::Fp32HemispherePairPlanar;
    const auto groups = (cols + w - 1) / w;
    const auto east = rows * (split ? (groups + 1) / 2 : groups);
    const auto west = rows * (split ? groups / 2 : groups);
    const auto bytes = b.slices.size();
    const auto east_words = (b.hemisphere_mask & 1) ? east * bytes : 0;
    const auto west_words = (b.hemisphere_mask & 2) ? west * bytes : 0;
    const auto total = east_words + west_words;
    const auto spans = bytes * ((east_words != 0) + (west_words != 0));
    const std::uint64_t begin = 0x102fff1u;
    std::vector<std::uint8_t> data(b.byte_size);
    for (std::size_t i = 0; i < data.size(); ++i)
        data[i] = static_cast<std::uint8_t>((i * 37) % 251 + 1);
    const auto packed = pack_binding_image(b, data, h);
    if (packed.data.size() != total * w ||
        packed.segments.size() != (b.address_stride == 1 ? spans : total))
        throw std::logic_error("planar image size or segment count");
    std::size_t pos = 0;
    visit_ddr_binding_words(b, h, begin, [&](auto word, const auto& labels) {
        const unsigned side = pos >= east_words;
        const auto local = side ? pos - east_words : pos;
        const auto per_plane = side ? west : east;
        const auto n = local % per_plane;
        const auto plane = local / per_plane;
        const auto byte = bytes - 1 - plane; // fixture stores planes in reverse
        const auto span = plane + (side && east_words ? bytes : 0);
        const auto row = b.base_row + n * b.address_stride;
        const auto& segment = packed.segments.at(b.address_stride == 1 ? span : pos);
        const auto j = b.address_stride == 1 ? n : 0;
        if (word.byte_offset != pos * w || word.hemisphere != side ||
            word.slice != b.slices[byte] || word.base_row != row || word.vector_count != 1 ||
            segment.hemisphere != side || segment.slice != word.slice ||
            segment.base_row + j != row || segment.byte_offset + j * w != pos * w ||
            segment.vector_count != (b.address_stride == 1 ? per_plane : 1))
            throw std::logic_error("physical word order");
        for (std::size_t k = 0; k < w; ++k) {
            const auto group = split ? 2 * (n / rows) + side : n / rows;
            const auto col = group * w + k;
            const auto i = ((n % rows) * cols + col) * bytes + byte;
            if (labels[k] != (col < cols ? begin + i + 1 : 0) ||
                packed.data.at(pos * w + k) != (col < cols ? data.at(i) : 0))
                throw std::logic_error("planar label or padding");
        }
        ++pos;
    });
    if (pos != total || unpack_binding_image(b, packed, h) != data)
        throw std::logic_error("planar coverage");
}

void test_words()
{
    BinaryProgram program;
    const auto& h = program.hardware;
    const std::uint64_t w = h.bytes_per_word;
    std::size_t checks = 0;
    for (const auto type : {BindingElementType::BF16, BindingElementType::F16, BindingElementType::F32}) {
        BinaryBinding b;
        b.access = BindingAccess::Output;
        b.element_type = type;
        const unsigned bytes = type == BindingElementType::F32 ? 4 : 2;
        b.layout = bytes == 2 ? BindingLayout::Fp16PairPlanar : BindingLayout::Fp32QuadPlanar;
        for (unsigned p = 0; p < bytes; ++p) b.slices.push_back(2 + bytes - p);
        b.base_row = 7;
        b.bank = 1;
        for (unsigned side : {1,2,3}) for (int stride : {1,3})
            for (std::uint64_t rows : {1,3})
                for (const auto cols : {w - 1, w, w + 1, 3 * w, std::uint64_t{1}}) {
                    b.shape = {rows,cols};
                    b.byte_size = rows * cols * bytes;
                    b.address_stride = stride;
                    b.hemisphere_mask = side;
                    check_words(b,h);
                    ++checks;
                }
        auto invalid = b;
        invalid.slices[0] = h.slices_per_hemisphere;
        const auto noop = [](auto, const auto&) {};
        reject("invalid slice",[&]{ visit_ddr_binding_words(invalid,h,0,noop); });
        invalid = b;
        invalid.base_row = h.sram_depth_rows - 1;
        reject("invalid row",[&]{ visit_ddr_binding_words(invalid,h,0,noop); });
        reject("label overflow",[&]{ visit_ddr_binding_words(b,h,0xffffffffu,noop); });

        auto pair = b;
        pair.layout = bytes == 2 ? BindingLayout::Fp16HemispherePairPlanar
                                 : BindingLayout::Fp32HemispherePairPlanar;
        pair.hemisphere_mask = 3;
        for (int stride : {1,3}) for (std::uint64_t rows : {1,3})
            for (auto columns : {w - 1, w, w + 1, 2 * w, 3 * w, 3 * w + 1, 4 * w + 3}) {
                pair.shape = {rows,columns};
                pair.byte_size = rows * columns * bytes;
                pair.address_stride = stride;
                check_words(pair, h);
                ++checks;
            }
        pair.shape = {1, 2 * w};
        pair.byte_size = 2 * w * bytes;
        pair.base_row = h.sram_depth_rows - 1;
        pair.address_stride = w;
        check_words(pair,h); // one word at the last address on each side
        ++checks;
        invalid = pair;
        invalid.hemisphere_mask = 1;
        reject("missing side",[&]{ visit_ddr_binding_words(invalid,h,0,noop); });
        invalid = pair;
        ++invalid.shape[1];
        invalid.byte_size += bytes;
        reject("split row overflow",[&]{ visit_ddr_binding_words(invalid,h,0,noop); });

        if (type == BindingElementType::F16) continue;
        b.shape = {3,2 * w + 5};
        b.byte_size = 3 * b.shape[1] * bytes;
        const auto source = describe(program,b);
        auto target = b;
        target.access = BindingAccess::Input;
        target.shape[1] = 2 * w; // one full word plus a 5-lane tail
        target.byte_size = 3 * target.shape[1] * bytes;
        target.hemisphere_mask = 1;
        target.address_stride = 1;
        const auto view = resolve_ddr_input(source,target,h,0,w);
        if (view.placements.size() != bytes) throw std::logic_error("padded view segments");
        for (unsigned i = 0; i < bytes; ++i) {
            const auto& piece = view.placements[i];
            if (piece.vector_count != 6 || view.addresses[i] != (9 * i + 3) * w)
                throw std::logic_error("padded view did not select the original bytes");
        }
        check_negative(source,target,h,w);
        target.shape[1] = w + 1;
        target.byte_size = 3 * (w + 1) * bytes;
        reject("cut a source word",[&]{resolve_ddr_input(source,target,h,0,w);});
    }
    std::cout << "planar_word_cases=" << checks << "\n";
}
} // namespace

int main(int argc,char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--word-order") {
        test_words();
        return 0;
    }
    if (argc<3) throw std::invalid_argument("provide at least two package folders");
    std::map<std::pair<unsigned,unsigned>,StoredDdrBinding> history;
    std::size_t edges=0;
    for (int i=1;i<argc;++i) {
        const auto dir=std::filesystem::path(argv[i]);
        auto program=read_binary_program(dir/"task0.ftlpu");
        std::ifstream f(dir/"launch.txt");
        if (!f) throw std::invalid_argument("missing launch.txt");
        unsigned binding=0;
        std::size_t matched=0;
        for(std::string line;std::getline(f,line);++binding) {
            if (!line.empty() && line.back()=='\r') line.pop_back();
            if (!line.starts_with("@ddr-columns:"))continue;
            const auto from=parse_column_reference(line);
            const auto& source=history.at({from.package,from.output});
            const auto& b=program.bindings;
            const auto it=std::find_if(b.begin(),b.end(),[&](const auto& item){
                return item.access==BindingAccess::Input && item.index==binding;
            });
            if (it==b.end())throw std::invalid_argument("missing consumer binding");
            const auto& h=program.hardware;
            std::cout<<"program="<<dir<<" input="<<binding<<" source="<<from.package
                     <<" start="<<from.first<<" bytes="<<it->byte_size<<std::flush;
            auto route=resolve_ddr_input(source,*it,h,0,from.first);
            if (route.placements.empty() || route.placements.size()!=route.addresses.size())
                throw std::runtime_error("empty route");
            std::size_t rows=0;
            for (const auto& item:route.placements)rows+=item.vector_count;
            std::cout<<" vectors="<<rows<<"\n";
            if (!matched) check_negative(source,*it,h,from.first);
            ++edges;
            ++matched;
        }
        if(i>1 && !matched) throw std::logic_error("disconnected input");
        for(const auto& b:program.bindings)if(b.access==BindingAccess::Output)
            history.emplace(std::make_pair(i-1,b.index),describe(program,b));
    }
    reject("signed ordinal",[]{parse_column_reference("@ddr-columns:-1:0:0");});
    reject("missing column",[]{parse_column_reference("@ddr-columns:1:0");});
    reject("extra field",[]{parse_column_reference("@ddr-columns:1:0:0:1");});
    std::cout<<"verified_bindings="<<edges<<"\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr<<" invalid planar link: "<<e.what()<<"\n";
    return 1;
}
