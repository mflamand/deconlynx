// No GPU required: compile with -std=c++17 -fsyntax-only.
#include "../src/gpu_memory_plan.hpp"
using deconlynx::GpuMemoryPlan;
using deconlynx::FftLayout;

constexpr FftLayout odd{{3,2,1},{5,4,2}};
constexpr GpuMemoryPlan shared{odd,true,64},separate{odd,false,64};
static_assert(shared.dense_psf()==192);
static_assert(shared.dense()==odd.buffer_bytes(false,true)+64);
static_assert(separate.dense(odd.real_bytes())==odd.buffer_bytes(true,false)+64);
static_assert(shared.without_psf()==4*(6+2*40)+192+8+64);
static_assert(shared.compressed(100,20)==shared.dense(20)-92);
static_assert(shared.compressed(0)==SIZE_MAX);
static_assert(shared.compressed(192)==SIZE_MAX);
static_assert(shared.compressed(193)==SIZE_MAX);
constexpr auto budget=shared.without_psf()+100+20;
static_assert(shared.pack_limit(budget,100,20)==100);
static_assert(shared.pack_limit(budget-1,100,20)==0);
static_assert(shared.pack_limit(0,1,0)==0);
static_assert(shared.pack_limit(SIZE_MAX,1,0)==191);
static_assert(shared.pack_limit(SIZE_MAX,192,0)==0);
static_assert(shared.pack_limit(SIZE_MAX,1,SIZE_MAX)==0);
static_assert(shared.compressed(100,SIZE_MAX)==SIZE_MAX);
static_assert(GpuMemoryPlan{odd,true,SIZE_MAX}.dense()==SIZE_MAX);
static_assert(GpuMemoryPlan{}.dense()==SIZE_MAX);
static_assert(GpuMemoryPlan{}.pack_limit(SIZE_MAX,1,0)==0);

// Recorded shared-work grid: hold measured weight and scratch sizes fixed
// to isolate the impact of replacing just the PSF, not both spectra.
constexpr GpuMemoryPlan boundary{{{2304,2304,92},{2464,2464,168}},true,4079910912ULL};
constexpr auto packed=boundary.compressed(3223229916ULL,946437416);
static_assert(boundary.dense_psf()==4083222528ULL);
static_assert(packed==22446119692ULL);
static_assert(boundary.dense(946437416)-packed==859992612ULL);
static_assert(packed<=22470973195ULL && boundary.dense(946437416)>22470973195ULL);
int main() {}
