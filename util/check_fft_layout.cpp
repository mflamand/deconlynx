// Compile with C++17 or later. No CUDA toolkit or device is required.
#include "../src/fft_layout.hpp"
using deconlynx::FftLayout;
using deconlynx::VolumeShape;

constexpr FftLayout odd{{3,2,1},{5,4,2}},even{{3,2,1},{6,4,2}};
static_assert(odd.valid() && even.valid());
static_assert(odd.spectrum()==VolumeShape{3,4,2});
static_assert(even.spectrum()==VolumeShape{4,4,2});
static_assert(odd.row_extra(true)==1 && even.row_extra(true)==2);
static_assert(!odd.row_extra(false) && !even.row_extra(false));
static_assert(odd.spectrum_bytes()==6*4*2*sizeof(float));
static_assert(even.spectrum_bytes()==8*4*2*sizeof(float));
static_assert(odd.buffer_bytes(false,true)==4*(6+2*40)+16*24+8);
static_assert(odd.buffer_bytes(true,false)-odd.buffer_bytes(false,true)==2*odd.real_bytes());
static_assert(!FftLayout{{4,1,1},{3,2,1}}.valid());
static_assert(!FftLayout{{1,1,1},{INT_MAX,2,1}}.valid());
static_assert(!FftLayout{{1,1,1},{INT_MAX,INT_MAX,INT_MAX}}.valid());
static_assert(FftLayout{}.buffer_bytes(false,false)==SIZE_MAX);
static_assert(FftLayout{{1,1,1},{1,1,1}}.spectrum_bytes()==8);
// Dense baseline before the planner substitutes compressed caches and adds scratch.
constexpr FftLayout boundary{{2304,2304,92},{2464,2464,168}};
static_assert(boundary.spectrum().volume()==510402816);
static_assert(boundary.buffer_bytes(false,true)==18279763976ULL);
int main() {}
