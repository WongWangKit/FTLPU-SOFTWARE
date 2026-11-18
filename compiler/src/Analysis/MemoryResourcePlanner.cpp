#include "ftlpu/compiler/Analysis/memory_resource_planner.hpp"

#include <algorithm>
#include <set>
#include <map>
#include <tuple>
#include <sstream>

namespace ftlpu::compiler::analysis {
namespace {
bool intersects(const std::vector<int64_t>& a, const std::vector<int64_t>& b)
{
    return std::any_of(a.begin(), a.end(), [&](int64_t x) {
        return std::find(b.begin(), b.end(), x) != b.end();
    });
}
bool sameResource(const MemoryResourceRegion& a, const MemoryResourceRegion& b)
{
    return (a.hemispheres & b.hemispheres) && intersects(a.banks,b.banks)
        && intersects(a.slices,b.slices);
}
bool liveTogether(const MemoryResourceRegion& a, const MemoryResourceRegion& b)
{
    return a.live_start < b.live_end && b.live_start < a.live_end;
}
bool queuesTogether(const MemoryResourceRegion& a, const MemoryResourceRegion& b)
{
    const auto overlaps=[](MemoryAccessInterval x,MemoryAccessInterval y) {
        return x.begin<y.end && y.begin<x.end;
    };
    const auto with=[&](MemoryAccessInterval x,const MemoryResourceRegion& r) {
        if(r.queue_accesses.empty())return overlaps(x,{r.live_start,r.live_end});
        return std::any_of(r.queue_accesses.begin(),r.queue_accesses.end(),
            [&](auto y){return overlaps(x,y);});
    };
    if(a.queue_accesses.empty())return with({a.live_start,a.live_end},b);
    return std::any_of(a.queue_accesses.begin(),a.queue_accesses.end(),
        [&](auto x){return with(x,b);});
}
}

bool MemoryResourcePlanner::valid(const MemoryResourceRegion& r) const
{
    if (limits_.hemispheres < 1 || limits_.hemispheres > 2 || limits_.rows <= 0
        || r.name.empty() || r.slices.empty() || r.banks.empty()
        || !r.hemispheres || (r.hemispheres & ~((1u << limits_.hemispheres)-1))
        || r.live_start < 0 || r.live_end <= r.live_start
        || (!r.storage && !r.reserve_queue)) return false;
    // Subtraction avoids accepting overflowed row endpoints.
    if (r.base_row < 0 || r.base_row > limits_.rows || r.rows < 0
        || (r.storage && r.rows == 0) || r.rows > limits_.rows-r.base_row)
        return false;
    if(!r.queue_accesses.empty() && !r.reserve_queue)return false;
    for(auto access:r.queue_accesses)
        if(access.begin<r.live_start || access.end>r.live_end || access.begin>=access.end)
            return false;
    const auto boundedUnique=[](const auto& values,int64_t limit) {
        std::set<int64_t> unique;
        for (auto value:values)
            if (value<0 || value>=limit || !unique.insert(value).second) return false;
        return true;
    };
    return boundedUnique(r.slices,limits_.slices) && boundedUnique(r.banks,limits_.banks);
}

bool MemoryResourcePlanner::conflicts(const MemoryResourceRegion& r)
{
    for (const auto& other:regions_) {
        if (!liveTogether(r,other) || !sameResource(r,other)) continue;
        if (r.reserve_queue && other.reserve_queue && queuesTogether(r,other)) {
            ++stats_.queue_rejections;
            stats_.blocking_region=other.name;
            return true;
        }
        if (r.storage && other.storage && r.base_row < other.base_row+other.rows
            && other.base_row < r.base_row+r.rows) {
            ++stats_.storage_rejections;
            stats_.blocking_region=other.name;
            return true;
        }
    }
    return false;
}

bool MemoryResourcePlanner::addConstraint(MemoryResourceRegion r)
{
    if (!valid(r)) return false;
    regions_.push_back(std::move(r));
    return true;
}

bool MemoryResourcePlanner::reserve(MemoryResourceRegion r)
{
    if (!valid(r) || conflicts(r)) return false;
    regions_.push_back(std::move(r));
    return true;
}

std::optional<MemoryResourceRegion> MemoryResourcePlanner::allocate(
    const MemoryResourceRequest& request)
{
    stats_ = {};
    std::optional<MemoryResourceRegion> best;
    int64_t bestSlack=limits_.rows;
    // Resource/lifetime/queue overlap is invariant while searching rows.
    // Preserve original constraint order, including the first blocker.
    using Route = std::tuple<std::vector<int64_t>,std::vector<int64_t>,unsigned>;
    std::map<Route,std::vector<std::pair<const MemoryResourceRegion*,bool>>> overlap;
    const auto select=[&](MemoryResourceRegion region) {
        region.queue_accesses=request.queue_accesses;
        ++stats_.candidates;
        if(!valid(region)) { ++stats_.capacity_rejections; return false; }
        auto [entry,inserted]=overlap.try_emplace(Route{region.slices,region.banks,region.hemispheres});
        if(inserted)for(const auto& other:regions_)
            if(liveTogether(region,other) && sameResource(region,other))
                entry->second.push_back({&other,region.reserve_queue && other.reserve_queue && queuesTogether(region,other)});
        for(const auto& [other,queueConflict]:entry->second) {
            if(queueConflict) {
                ++stats_.queue_rejections;stats_.blocking_region=other->name;return false;
            }
            if(region.storage && other->storage && region.base_row<other->base_row+other->rows
                && other->base_row<region.base_row+region.rows) {
                ++stats_.storage_rejections;stats_.blocking_region=other->name;return false;
            }
        }
        if(!request.prefer_tight_fit) {
            regions_.push_back(std::move(region));
            return true;
        }
        // Score the containing free interval, across all requested planes.
        // Equal scores retain caller route preference and row order.
        int64_t begin=0,end=limits_.rows;
        for(const auto& item:entry->second) {
            const auto& other=*item.first;
            if(!other.storage)continue;
            if(other.base_row+other.rows<=region.base_row)
                begin=std::max(begin,other.base_row+other.rows);
            if(other.base_row>=region.base_row+region.rows)
                end=std::min(end,other.base_row);
        }
        const auto slack=end-begin-region.rows;
        if(!best || slack<bestSlack) { best=std::move(region);bestSlack=slack; }
        return false;
    };
    const auto finish=[&]() -> std::optional<MemoryResourceRegion> {
        if(best)regions_.push_back(*best);
        return best;
    };
    if (request.prefer_low_rows) {
        std::set<int64_t> rows(request.row_candidates.begin(),request.row_candidates.end());
        for (const auto& c:request.candidates) rows.insert(c.min_row);
        if (request.search_rows)
            for (const auto& r:regions_)
                if (r.storage && request.live_start<r.live_end && r.live_start<request.live_end)
                    rows.insert(r.base_row+r.rows);
        for (auto row:rows) for (const auto& c:request.candidates) {
            if (row<c.min_row) continue;
            MemoryResourceRegion region{request.name,c.slices,c.banks,c.hemispheres,
                row,request.rows,request.live_start,request.live_end,true,request.reserve_queue};
            if(select(region))return regions_.back();
        }
        return finish();
    }
    for (const auto& candidate:request.candidates) {
        MemoryResourceRegion region{request.name,candidate.slices,candidate.banks,
            candidate.hemispheres,candidate.min_row,request.rows,
            request.live_start,request.live_end,true,request.reserve_queue};
        if (!valid(region)) { ++stats_.capacity_rejections; continue; }
        std::set<int64_t> rows{candidate.min_row};
        for (auto row:request.row_candidates)
            if (row>=candidate.min_row) rows.insert(row);
        if (request.search_rows)
            for (const auto& other:regions_)
                if (other.storage && liveTogether(region,other) && sameResource(region,other)
                    && other.base_row+other.rows>=candidate.min_row)
                    rows.insert(other.base_row+other.rows);
        for (auto row:rows) {
            region.base_row=row;
            if(select(region))return regions_.back();
        }
    }
    return finish();
}

std::string MemoryResourcePlanner::failureDescription() const
{
    std::ostringstream out;
    out << "resource search: candidates=" << stats_.candidates
        << ", capacity=" << stats_.capacity_rejections
        << ", storage=" << stats_.storage_rejections
        << ", queue=" << stats_.queue_rejections;
    if(!stats_.blocking_region.empty())out<<", last_blocker="<<stats_.blocking_region;
    return out.str();
}
} // namespace ftlpu::compiler::analysis
