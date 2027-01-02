// Compile with -std=c++17 -fsyntax-only; no GPU required.
#include "../src/execution_plan.hpp"
using namespace deconlynx;
constexpr FftCandidate candidate{{12,12,7},true,1024,3.5,2};
static_assert(candidate.slot()==5 && candidate.timed());
static_assert(candidate.fits(1024) && !candidate.fits(1023));
static_assert(candidate.faster_than({}) && !candidate.faster_than(candidate));
static_assert(!FftCandidate{{1,2,3},false,SIZE_MAX,1}.timed());
static_assert(!FftCandidate{{1,2,3},false,1,0}.timed());
int main() {}
