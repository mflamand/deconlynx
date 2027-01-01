// nvcc -std=c++17 -arch=native util/check_cufft_plan.cu -lcufft -o check_cufft_plan
#include "../src/cufft_plan.hpp"
#include "../src/gpu_buffer.hpp"
#include <cmath>
#include <cstdio>
#include <type_traits>

using deconlynx::CufftPlan;
using deconlynx::GpuBuffer;
static_assert(!std::is_copy_constructible_v<CufftPlan>);
static_assert(!std::is_copy_assignable_v<CufftPlan>);
static_assert(std::is_nothrow_move_constructible_v<CufftPlan>);
static_assert(std::is_nothrow_move_assignable_v<CufftPlan>);
static_assert(std::is_nothrow_destructible_v<CufftPlan>);

#define CHECK(x) do { if(!(x)){ std::fprintf(stderr,"failed line %d: %s\n",__LINE__,#x); return 1; } } while(0)

static int trial(bool reject)
{
    constexpr int x=17,y=9,z=8,n=x*y*z;
    GpuBuffer<float> real;
    GpuBuffer<cufftComplex> spectrum;
    GpuBuffer<unsigned char> scratch;
    CufftPlan a,b;
    std::size_t fw=0,inv=0;
    CHECK(!a && a.set_work_area(nullptr)==CUFFT_INVALID_PLAN);
    CHECK(a.make3d(z,y,x,CUFFT_R2C,&fw)==CUFFT_SUCCESS);
    const auto original=a.get();
    CHECK(a.make3d(z,y,x,CUFFT_R2C,&fw)==CUFFT_INVALID_PLAN && a.get()==original);
    // Reject the second half before cuFFT can launch on an empty grid.
    CHECK(b.make3d(z,y,0,CUFFT_C2R,&inv)==CUFFT_INVALID_SIZE && !b);
    if(reject) return 0; // destructor also releases the successful first plan
    CHECK(b.make3d(z,y,x,CUFFT_C2R,&inv)==CUFFT_SUCCESS);
    CufftPlan f(std::move(a)),r;
    CHECK(!a && f.get()==original);
    CHECK(r.make3d(8,8,8,CUFFT_R2C,nullptr)==CUFFT_SUCCESS);
    r=std::move(b); // replace a live auto-allocated probe
    auto &same=r;
    r=std::move(same);
    CHECK(!b && r);
    CHECK(scratch.allocate(fw>inv?fw:inv)==cudaSuccess);
    if(scratch){
        CHECK(f.set_work_area(scratch.data())==CUFFT_SUCCESS);
        CHECK(r.set_work_area(scratch.data())==CUFFT_SUCCESS);
    }
    CHECK(real.allocate(n)==cudaSuccess);
    CHECK(spectrum.allocate((x/2+1)*y*z)==cudaSuccess);
    float data[n];
    for(int i=0;i<n;++i) data[i]=float(i%13);
    CHECK(cudaMemcpy(real.data(),data,sizeof(data),cudaMemcpyHostToDevice)==cudaSuccess);
    CHECK(cufftExecR2C(f.get(),real.data(),spectrum.data())==CUFFT_SUCCESS);
    CHECK(cufftExecC2R(r.get(),spectrum.data(),real.data())==CUFFT_SUCCESS);
    CHECK(cudaMemcpy(data,real.data(),sizeof(data),cudaMemcpyDeviceToHost)==cudaSuccess);
    for(int i=0;i<n;++i) CHECK(std::fabs(data[i]/n-float(i%13))<1e-4f);
    CHECK(f.reset()==CUFFT_SUCCESS && f.reset()==CUFFT_SUCCESS && !f);
    return 0;
}

int main()
{
    for(int i=0;i<8;++i) CHECK(trial(i%2==0)==0);
    // Let cuFFT run its process-exit cleanup before CUDA context teardown.
    CHECK(cudaDeviceSynchronize()==cudaSuccess);
    std::puts("CufftPlan: rejected pairs, moves, shared workspace and round trips passed");
}
