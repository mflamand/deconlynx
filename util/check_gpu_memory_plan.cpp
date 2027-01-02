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
using Weights=GpuMemoryPlan::Weights;
using Mode=Weights::Mode;
constexpr Weights block{128},partial{129};
static_assert(Weights{1}.minimum()==16 && block.minimum()==16);
static_assert(partial.groups()==2 && partial.minimum()==24);
static_assert(partial.dense()==516 && partial.reserve()==296);
static_assert(partial.preflight(false,true)==0);
static_assert(partial.preflight(true,false)==516 && partial.preflight(true,true)==296);
static_assert(partial.packed(0)==24 && partial.packed(4)==40);
static_assert(partial.choose(4,40).mode==Mode::packed);
static_assert(partial.choose(4,39).mode==Mode::rejected);
static_assert(partial.choose(0,23).mode==Mode::rejected);
static_assert(partial.choose(SIZE_MAX,SIZE_MAX).mode==Mode::rejected);
static_assert(Weights{0}.reserve()==SIZE_MAX && Weights{0}.dense()==SIZE_MAX);
static_assert(Weights{std::size_t(INT_MAX)+1}.packed(0)==SIZE_MAX);
// Four groups with 136 payload words exactly fill the ordinary reservation.
constexpr Weights four{512};
static_assert(four.packed(136)==four.reserve());
static_assert(four.choose(136,SIZE_MAX).mode==Mode::packed);
static_assert(four.choose(140,SIZE_MAX).mode==Mode::streamed);
static_assert(four.choose(140,SIZE_MAX).bytes==four.reserve());
static_assert(four.choose(140,four.reserve()).mode==Mode::rejected);
static_assert(four.choose(140,four.packed(140)).mode==Mode::packed);
constexpr auto weights=boundary.weights();
static_assert(weights.dense()==4079910912ULL);
static_assert(weights.reserve()==1147474952 && weights.minimum()==63748616);
static_assert(weights.packed(220672200)==946437416);
static_assert(boundary.compressed(3223229916ULL,weights.packed(220672200))==packed);
static_assert(boundary.compressed(3223229916ULL,weights.dense())>22470973195ULL);
constexpr bool workspace_cases() {
    using P=GpuMemoryPlan;
    constexpr P::Workspace options{100,40};
    bool compact=false;
    return options.select(P::AUTO_WORK,140,compact)==140 && !compact &&
           options.select(P::AUTO_WORK,139,compact)==100 && compact &&
           options.select(P::SEPARATE_WORK,139,compact)==SIZE_MAX &&
           options.select(P::SHARED_WORK,140,compact)==100 && compact &&
           options.select(P::AUTO_WORK,99,compact)==SIZE_MAX &&
           P::Workspace{SIZE_MAX-5,6}.bytes(false)==SIZE_MAX;
}
static_assert(workspace_cases());
using Scratch=GpuMemoryPlan::Scratch;
static_assert(Scratch{}.peak()==0);
static_assert(Scratch{42,17}.peak()==42 && Scratch{17,42}.peak()==42);
static_assert(Scratch{0,SIZE_MAX}.peak()==SIZE_MAX);
static_assert(Scratch{SIZE_MAX,0}.peak()==SIZE_MAX);
static_assert(Scratch{4079910912ULL,4079910912ULL}.peak()==boundary.scratch);
using Assembly=GpuMemoryPlan::Assembly;
constexpr Assembly stack{2304,2304,93};
static_assert(stack.plane()==5308416 && stack.bytes()==1995964416);
static_assert(stack.fits(stack.bytes()) && !stack.fits(stack.bytes()-1));
static_assert(!Assembly{0,1,1}.fits(SIZE_MAX));
static_assert(!Assembly{1,-1,1}.fits(SIZE_MAX));
static_assert(!Assembly{INT_MAX,2,1}.fits(SIZE_MAX));
static_assert(!Assembly{1,1,INT64_MAX}.fits(SIZE_MAX));
static_assert(Assembly{65536,1024,64}.bytes()==17448304640ULL);
using Budget=GpuMemoryPlan::Budget;
static_assert(Budget::from_free(100).limit==93 && Budget::from_free(99).limit==93);
static_assert(Budget::from_free(0).limit==0);
static_assert(Budget::from_free(SIZE_MAX).limit==SIZE_MAX/100*93+(SIZE_MAX%100*93+99)/100);
static_assert(Budget{100}.capped(95).limit==95 && Budget{100}.capped(110).limit==100);
static_assert(!Budget{SIZE_MAX}.fits(SIZE_MAX) && !Budget{SIZE_MAX}.fits(SIZE_MAX-1,2));
static_assert(Budget{100}.fits(70,30) && !Budget{100}.fits(70,31));
static_assert(Budget{100}.remaining(30)==70 && Budget{100}.remaining(101)==0);
static_assert(Budget{22470973195ULL}.remaining(packed)==24853503);
int main() {}
