#include "../src/host_volume.hpp"
#include <cstdio>
#include <fftw3.h>

using deconlynx::HostVolume;
using deconlynx::VolumeShape;
using Image=HostVolume<float>;
static_assert(!std::is_copy_constructible_v<Image> && !std::is_copy_assignable_v<Image>);
static_assert(std::is_nothrow_move_constructible_v<Image>);
static_assert(std::is_nothrow_move_assignable_v<Image>);
static_assert(std::is_nothrow_destructible_v<Image>);
static_assert(std::is_same_v<decltype(std::declval<const Image &>().view()(0,0,0)),const float &>);

#define CHECK(x) do { if(!(x)){ std::fprintf(stderr,"failed line %d: %s\n",__LINE__,#x); return 1; } } while(0)

int main()
{
    constexpr VolumeShape s{13,7,3};
    for(int i=0;i<32;++i){
        Image a,b;
        CHECK(!a && !a.view() && !a.bytes());
        CHECK(!a.allocate({}) && !a.allocate({INT_MAX,INT_MAX,2}));
        CHECK(a.allocate(s) && a.size()==273 && a.bytes()==273*sizeof(float));
        auto original=a.data();
        CHECK(reinterpret_cast<std::uintptr_t>(original)%FIM_ALIGNMENT==0);
        CHECK(fftwf_alignment_of(original)==0);
        CHECK(!a.allocate(s) && a.data()==original);
        a.view()(12,6,2)=42;
        Image c(std::move(a));
        CHECK(!a && !a.view() && !a.size() && c.data()==original);
        CHECK(b.allocate({2,2,2}));
        b=std::move(c);
        auto &same=b;
        b=std::move(same);
        CHECK(!c && b.data()==original && b.shape()==s && b.view()(12,6,2)==42);
        float *p=b.release();
        CHECK(!b && !b.bytes() && !b.release() && p==original);
        CHECK(!a.take_fim(p,{}) && p==original);
        CHECK(a.take_fim(p,s) && !p && a.data()==original);
        float *other=static_cast<float *>(fim_malloc(s.bytes<float>()));
        CHECK(!a.take_fim(other,s) && other);
        CHECK(b.take_fim(other,s) && !other);
        fim_free(b.release()); // same contract as the C output caller
        a.reset();
        a.reset();
        CHECK(!a && a.allocate(s)); // scope exit frees this last image
    }
    std::puts("HostVolume: FIM alignment, FFTW alignment, moves, views and C handoffs passed");
}
