#pragma once
#include "ftlpu/software/runtime/row_table_input.hpp"
#include "ftlpu/software/runtime/engram_hash.hpp"
#include <filesystem>
#include <fstream>
#include <iterator>
#include <unordered_set>

// Test-harness DDR initialization only. No lookup payload is gathered into a
// host activation tensor: sparse rows retain their real full-table addresses.
struct TableInputFixture {
    ftlpu::software::runtime::RowTableInput table;
    std::vector<std::uint64_t> cached_rows;
    std::vector<std::uint64_t> index_upload;
    std::vector<std::uint8_t> cache;
    static std::vector<std::uint8_t> read(const std::filesystem::path& path) {
        std::ifstream file(path,std::ios::binary);
        if(!file)throw std::runtime_error("missing table fixture: "+path.string());
        return {std::istreambuf_iterator<char>(file),{}};
    }
    static std::vector<std::uint64_t> ids(const std::filesystem::path& path) {
        const auto bytes=read(path);
        if(bytes.size()%8)throw std::runtime_error("invalid uint64 table index file");
        std::vector<std::uint64_t> result(bytes.size()/8);
        for(std::size_t i=0;i<bytes.size();++i)result[i/8]|=std::uint64_t(bytes[i])<<(8*(i%8));
        return result;
    }
    static TableInputFixture load(const std::filesystem::path& path) {
        TableInputFixture fixture;
        std::ifstream file(path);std::string magic,indices,rows,data;
        file>>magic>>fixture.table.ddr_base>>fixture.table.table_rows>>fixture.table.row_elements>>fixture.table.row_stride_bytes;
        const bool indexed = magic=="BF16_ROW_TABLE_INDEXED_V1";
        if (indexed) {
            std::uint64_t addr; if (!(file >> addr) || addr%ftlpu::hw::kPhysicalVectorBytes)
                throw std::runtime_error("invalid device index address");
            fixture.table.index_ddr_base=addr;
        }
        file.ignore(std::numeric_limits<std::streamsize>::max(),'\n');
        std::getline(file,indices);std::getline(file,rows);std::getline(file,data);
        if(!file || (!indexed && magic!="BF16_ROW_TABLE_V1"))throw std::runtime_error("invalid BF16 table manifest");
        auto resolve=[&](std::string s) { if(!s.empty() && s.back()=='\r')s.pop_back();return path.parent_path()/s; };
        fixture.table.indices=ids(resolve(indices));fixture.cached_rows=ids(resolve(rows));fixture.cache=read(resolve(data));
        if(!fixture.table.row_elements || fixture.table.row_elements>UINT64_MAX/2 ||
            fixture.cached_rows.size()>UINT64_MAX/(2*fixture.table.row_elements) ||
            fixture.cache.size()!=fixture.cached_rows.size()*fixture.table.row_elements*2)
            throw std::runtime_error("BF16 sparse table payload extent mismatch");
        std::unordered_set<std::uint64_t> resident(fixture.cached_rows.begin(),fixture.cached_rows.end());
        if(resident.size()!=fixture.cached_rows.size())throw std::runtime_error("duplicate sparse table row");
        for(auto id:fixture.table.indices)if(!resident.contains(id))throw std::runtime_error("requested table row absent from fixture");
        if (indexed) {
            fixture.table.device_index_count=fixture.table.indices.size();
            fixture.index_upload.swap(fixture.table.indices);
        }
        return fixture;
    }
    void initialize(ftlpu::C2cDmaSystem& system) const {
        using namespace ftlpu::software::runtime;
        if(table.index_ddr_base) {
            constexpr auto width=ftlpu::hw::kPhysicalVectorBytes;
            for(std::size_t i=0;i<index_upload.size();i+=width/4) {
                ftlpu::C2cVector v{};
                for(std::size_t j=0;j<width/4 && i+j<index_upload.size();++j) {
                    if(index_upload[i+j]>UINT32_MAX)throw std::out_of_range("index exceeds u32");
                    for(unsigned byte=0;byte<4;++byte) {
                        const auto k=j*4+byte;
                        v.payload[k/ftlpu::hw::kLanesPerTile][k%ftlpu::hw::kLanesPerTile]=
                            std::uint8_t(index_upload[i+j]>>(8*byte));
                    }
                }
                system.ddr4().initialize_vector(*table.index_ddr_base+i*4,v);
            }
        }
        auto requests=make_table_row_requests(cached_rows,table.table_rows,table.ddr_base,table.row_stride_bytes,table.row_elements*2);
        for(std::size_t row=0;row<requests.size();++row)
            for(std::size_t offset=0;offset<requests[row].bytes;offset+=ftlpu::hw::kPhysicalVectorBytes) {
                ftlpu::C2cVector v;
                for(std::size_t byte=0;byte<ftlpu::hw::kPhysicalVectorBytes;++byte)
                    v.payload[byte/ftlpu::hw::kLanesPerTile][byte%ftlpu::hw::kLanesPerTile]=
                        cache[row*table.row_elements*2+offset+byte];
                system.ddr4().initialize_vector(requests[row].address+offset,v);
            }
    }
};
