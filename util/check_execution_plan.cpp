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
}
