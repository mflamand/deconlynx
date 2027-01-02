#pragma once
#include "gpu_memory_plan.hpp"
#include "tile_plan.h"
#include <vector>

namespace deconlynx {

// Metadata only. A candidate never owns cuFFT handles or device storage.
// Keep the disk slot tied to the grid and storage mode that were measured.
struct FftCandidate {
    VolumeShape grid{};
    bool shared=false;
    std::size_t bytes=SIZE_MAX;
    double ms=0;
    std::size_t index=0;

    constexpr bool fits(std::size_t limit) const noexcept {
        return grid.fits_int() && bytes && GpuMemoryPlan::Budget{limit}.fits(bytes);
    }
    constexpr bool timed() const noexcept {
        return ms>0 && ms<1e6 && fits(SIZE_MAX);
    }
    constexpr bool faster_than(const FftCandidate &other) const noexcept {
        return timed() && (!other.timed() || ms<other.ms);
    }
    constexpr std::size_t slot() const noexcept { return 2*index+shared; }
};
// Candidate order is part of the persistent cache format. CUDA owns the
// probes; this policy accepts callbacks so it can also run without a GPU.
class FftPlanner {
    using grid=VolumeShape;
    using WorkOptions=GpuMemoryPlan::Workspace;
    grid base;
    int bq;
    GpuMemoryPlan::Work mode;
    grid candidates[8]{};

    // Stop at 12.5% extra length; the joint volume limit below is stricter.
    static int smooth_length(int base,int largest,int alignment)
    {
        if(base<=0) return 0;
        for(std::int64_t n=base;n<=base+std::int64_t(base)/8 && n<=INT_MAX;n++){
            if(n%alignment) continue;
            std::int64_t rest=n;
            const int primes[]={2,3,5,7,11,13};
            for(int p:primes)
                if(p<=largest) while(rest%p==0) rest/=p;
            if(rest==1) return int(n);
        }
        return base;
    }
public:
    FftPlanner(grid shape,int quality,GpuMemoryPlan::Work policy)
        :base(shape),bq(quality),mode(policy)
    {
        auto smooth=[&](int factor,int align){
            return grid{smooth_length(base.x,factor,align),smooth_length(base.y,factor,align),
                        bq==1 ? base.z : smooth_length(base.z,7,1)};
        };
        // Preserve BQ1 depth: extending partial axial support changes boundaries.
        // Include 11/13-friendly sizes and XY-only padding for tight budgets.
        grid xy=smooth(11,4);
        xy.z=base.z;
        grid nearby=xy;
        if(bq==2) nearby.z=smooth_length(base.z,13,1);
        const grid ordered[]={base,xy,nearby,smooth(11,4),smooth(7,1),smooth(7,4),smooth(5,4),smooth(3,4)};
        static_assert(sizeof ordered==sizeof candidates);
        for(std::size_t i=0;i<8;i++) candidates[i]=ordered[i];
    }
    bool eligible(grid d) const {
        return d.fits_int() && d.contains(base) &&
               d.volume()<=base.volume()+base.volume()/5 && (bq!=1 || d.z==base.z);
    }
    grid restore(std::size_t slot) const {
        if(slot/2>=8 || !WorkOptions::allowed(mode,slot%2)) return {};
        auto d=candidates[slot/2];
        return eligible(d)?d:grid{};
    }
    struct Result {
        FftCandidate best,original;
        std::size_t next_limit=SIZE_MAX;
    };
    template<class Estimate,class Measure,class Observe>
    Result search(std::size_t limit,Estimate estimate,Measure measure,Observe observe) const {
        Result result;
        for(std::size_t i=0;i<8;++i){
            auto d=candidates[i];
            bool duplicate=false;
            for(std::size_t j=0;j<i;++j) if(d==candidates[j]) duplicate=true;
            if(duplicate || !eligible(d)) continue;
            // Probe scratch once per grid, not once per storage mode.
            const WorkOptions options{estimate(d),d.bytes<float>()};
            for(bool compact:{false,true}){
                if(!WorkOptions::allowed(mode,compact)) continue;
                FftCandidate trial{d,compact,options.bytes(compact),0,i};
                if(!trial.fits(limit)){
                    if(trial.bytes<result.next_limit) result.next_limit=trial.bytes;
                    observe(trial,false);
                    continue;
                }
                if(!i && !result.original.fits(limit)) result.original=trial;
                trial.ms=measure(d,compact);
                observe(trial,true);
                if(trial.faster_than(result.best)) result.best=trial;
            }
        }
        return result;
    }
    std::vector<grid> spectrum_grids() const {
        std::vector<grid> grids;
        auto add=[&](grid d){
            if(!eligible(d)) return;
            for(auto other:grids) if(d==other) return;
            grids.push_back(d);
        };
        add(base);
        for(int prime:{11,7,5,3}){
            int x=smooth_length(base.x,prime,4),y=smooth_length(base.y,prime,4);
            add({x,y,base.z});
            if(bq==2){
                int z=smooth_length(base.z,7,1);
                add({x,y,smooth_length(base.z,13,1)});
                add({x,y,z});
                add({base.x,base.y,z});
            }
        }
        return grids;
    }
    // For measured PSFs favor lower memory within the 2% timing window.
    static FftCandidate spectrum_choice(const std::vector<FftCandidate> &fits) {
        FftCandidate fastest,best;
        for(auto &r:fits) if(r.faster_than(fastest)) fastest=r;
        for(auto &r:fits) if(r.timed() && r.ms<=fastest.ms*1.02 && r.bytes<best.bytes) best=r;
        return best;
    }
};
// The process cache owns metadata only. Its nested disk adapter is defined
// in the CUDA translation unit, where driver/device identifiers are known.
class FftPlanCache {
public:
    struct Disk;
    struct Key {
        int device,bq;
        VolumeShape input,base;
        GpuMemoryPlan::Work mode;
        bool packed;
        constexpr bool operator==(const Key &k) const noexcept {
            return device==k.device && bq==k.bq && input==k.input && base==k.base &&
                   mode==k.mode && packed==k.packed;
        }
    };
private:
    struct Entry { Key key{}; FftCandidate value{}; };
    Entry entries[128]{};
    unsigned next=0;
    std::int64_t width=0,height=0,depth=0;
    int pad=0;
public:
    void image(std::int64_t m,std::int64_t n,std::int64_t p,int padding) {
        if(width==m && height==n && depth==p && pad==padding) return;
        for(auto &e:entries) e={};
        next=0;
        width=m; height=n; depth=p; pad=padding;
    }
    FftCandidate *find(const Key &k) {
        for(auto &e:entries) if(e.key==k && e.value.timed()) return &e.value;
        return nullptr;
    }
    void store(const Key &k,FftCandidate value) {
        if(!value.timed()) return;
        if(auto old=find(k)) *old=value;
        else entries[next++%128]={k,value};
    }
};
// All tiles have the same depth. A repeated XY shape contributes another
// iteration cost but never a second allocation. Shapes beyond the small
// cache are remeasured rather than silently omitted from the peak.
class TilePlan {
    dw_tile_plan &p;
public:
    explicit TilePlan(dw_tile_plan &state):p(state) {}
    bool repeat(std::int64_t x,std::int64_t y) {
        for(int i=0;i<p.unique;++i){
            const auto &shape=p.shapes[i];
            if(shape.x==x && shape.y==y){
                ++p.visited;
                p.score+=shape.ms;
                return true;
            }
        }
        return false;
    }
    void measure(std::int64_t x,std::int64_t y,std::size_t bytes,double ms) {
        if(p.unique<32) p.shapes[p.unique++]={x,y,ms};
        ++p.visited;
        if(ms<=0) p.untimed=1;
        p.score+=ms;
        if(bytes>p.peak) p.peak=bytes;
    }
    static bool fits(const dw_tile_plan &state) {
        return state.width>0 && state.height>0 && state.depth>0 && state.side>0 &&
               state.overlap>=0 && state.tiles>0 && state.visited==state.tiles &&
               state.peak && GpuMemoryPlan::Budget{state.budget}.fits(state.peak);
    }
    static bool resident(GpuMemoryPlan::Budget budget,std::size_t peak,
                         GpuMemoryPlan::Assembly output) {
        return budget.fits(peak,output.bytes());
    }
    static bool resident(const dw_tile_plan &state) {
        return fits(state) && resident({state.budget},state.peak,{state.width,state.height,state.depth});
    }
};

// Immutable decision at the SHB boundary. Resolve one plan per actual
// tile: edge tiles can use different FFTs. The tile budget already excludes
// the resident output, so never subtract the accumulator a second time.
struct ExecutionPlan {
    enum class Output { direct, disk, resident };
    VolumeShape input,base;
    FftCandidate fft;
    GpuMemoryPlan::Budget budget;
    int bq,tiles,overlap;
    bool packed_weights,compressed_psf;
    Output output;

    constexpr bool valid() const noexcept {
        if(!FftLayout{input,base}.valid() || !fft.fits(budget.limit) ||
           !fft.grid.contains(base) || bq<0 || bq>2 || tiles<1 || overlap<0) return false;
        // Circular convolution must retain its period. BQ1 may pad XY only.
        if(!bq && (!(fft.grid==base) || packed_weights)) return false;
        if(bq==1 && fft.grid.z!=base.z) return false;
        if((tiles==1)!=(output==Output::direct) || (tiles==1 && overlap)) return false;
        if(compressed_psf && (tiles!=1 || !fft.shared || !packed_weights)) return false;
        // Check even a cache hit against the minimum possible storage.
        const GpuMemoryPlan memory{{input,fft.grid},fft.shared};
        const auto weights=memory.weights();
        const auto cost=compressed_psf?
            GpuMemoryPlan::add(memory.without_psf(),weights.minimum()):
            memory.dense(weights.preflight(bq>0,packed_weights));
        return cost<=fft.bytes;
    }
    constexpr int layout() const noexcept {
        return int(fft.shared) | (int(packed_weights)<<1);
    }
};
} // namespace deconlynx
