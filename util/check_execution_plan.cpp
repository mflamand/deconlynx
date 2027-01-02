// Compile with -std=c++17 -fsyntax-only; no GPU required.
#include "../src/execution_plan.hpp"
using namespace deconlynx;
constexpr FftCandidate candidate{{12,12,7},true,1024,3.5,2};
static_assert(candidate.slot()==5 && candidate.timed());
static_assert(candidate.fits(1024) && !candidate.fits(1023));
static_assert(candidate.faster_than({}) && !candidate.faster_than(candidate));
static_assert(!FftCandidate{{1,2,3},false,SIZE_MAX,1}.timed());
static_assert(!FftCandidate{{1,2,3},false,1,0}.timed());
#include <cassert>
int main() {
    using P=GpuMemoryPlan;
    assert(!FftPlanner({},2,P::AUTO_WORK).restore(0).volume());
    FftPlanner planner({8,8,8},1,P::AUTO_WORK);
    assert(planner.restore(0).z==8 && !planner.restore(16).volume());
    int probes=0,measures=0;
    auto result=planner.search(1024,[&](auto){++probes;return 1024u;},
        [&](auto,bool shared){assert(shared);++measures;return 3.;},[](auto,bool){});
    assert(probes==1 && measures==1 && result.best.shared && result.next_limit==3072);
    auto failed=planner.search(4096,[](auto){return 1024u;},
        [](auto,bool){return 0.;},[](auto,bool){});
    assert(!failed.best.timed() && failed.original.bytes==3072);
    for(auto d:FftPlanner({1370,1370,115},1,P::AUTO_WORK).spectrum_grids()) assert(d.z==115);
    auto best=FftPlanner::spectrum_choice({{{8,8,8},true,500,1.0},
                                          {{8,8,9},true,450,1.02},
                                          {{8,8,10},true,400,1.03}});
    assert(best.bytes==450);
    FftPlanCache cache;
    cache.image(2048,2048,39,192);
    FftPlanCache::Key key{0,2,{8,8,7},{10,10,7},P::AUTO_WORK,false};
    cache.store(key,candidate);
    assert(cache.find(key) && cache.find(key)->slot()==5);
    auto different=key;
    different.device=1;
    assert(!cache.find(different));
    different=key; different.packed=true;
    assert(!cache.find(different));
    cache.image(2048,2048,39,192);
    assert(cache.find(key));
    cache.image(2048,2048,39,128);
    assert(!cache.find(key));
    cache.store(key,{});
    assert(!cache.find(key));
    for(int i=0;i<=128;i++){different=key; different.device=i; cache.store(different,candidate);}
    assert(!cache.find(key) && cache.find(different));
    dw_tile_plan state{2048,2048,39,1024,192,4,671089640};
    TilePlan tiles(state);
    assert(!tiles.repeat(1216,1216));
    tiles.measure(1216,1216,1000,3);
    assert(!TilePlan::fits(state));
    for(int i=0;i<3;++i) assert(tiles.repeat(1216,1216));
    assert(state.score==12 && state.unique==1 && state.peak==1000);
    assert(TilePlan::resident(state));
    --state.budget;
    assert(TilePlan::fits(state) && !TilePlan::resident(state));
    dw_tile_plan edge{2304,2304,39,1152,192,2,1000};
    TilePlan(edge).measure(12,13,400,1);
    TilePlan(edge).measure(13,12,1001,0);
    assert(edge.untimed && edge.peak==1001 && !TilePlan::fits(edge));
    using Output=ExecutionPlan::Output;
    ExecutionPlan run{{8,8,7},{10,10,7},{{12,12,7},true,50000},{50000},2,4,192,true,false,Output::resident};
    assert(run.valid() && run.layout()==3);
    run.budget.limit--;
    assert(!run.valid());
    run.budget.limit++;
    run.compressed_psf=true;
    assert(!run.valid());
    run.tiles=1; run.overlap=0; run.output=Output::direct;
    assert(run.valid());
    run.bq=0;
    assert(!run.valid());
    run.compressed_psf=false; run.packed_weights=false; run.fft.grid=run.base;
    assert(run.valid());
    run.bq=1; run.fft.grid.z++;
    assert(!run.valid());
    run.bq=2; run.fft.bytes=100;
    assert(!run.valid());
}
