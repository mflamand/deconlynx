#include "opencl_host.h"
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <cstddef>
#include <memory>
#include <new>
#include <utility>

// The saved text must exactly match the current, locally derived choice.
// A stale, truncated or unrelated file can never supply FFT dimensions.
int dw_cl_grid_cache(const ClGridRequest *r,cl_device_id dev,int version,
                     ClGridAction action) try
{
    namespace fs=std::filesystem;
    const char *overrideDir=std::getenv("DW_CL_FFT_CACHE");
    fs::path dir;
    if(overrideDir) {
        if(!*overrideDir || !std::strcmp(overrideDir,"off")) return 0;
        dir=overrideDir;
    } else {
#ifdef _WIN32
        auto root=std::getenv("LOCALAPPDATA");
        if(!root || !*root) return 0;
        dir=fs::path(root)/"Deconwolf"/"vkfft-grid";
#else
        auto root=std::getenv("XDG_CACHE_HOME");
        auto home=std::getenv("HOME");
        if(root && *root=='/') dir=root;
        else if(home && *home) dir=fs::path(home)/".cache";
        else return 0;
        dir/="deconwolf/vkfft-grid";
#endif
    }
    std::ostringstream key;
    key.imbue(std::locale::classic());
    key<<"shbcl2-f32-v1 "<<version<<' '<<r->device<<' '<<r->bq;
    for(auto field : {CL_DEVICE_VENDOR,CL_DEVICE_NAME,CL_DRIVER_VERSION,CL_DEVICE_VERSION}) {
        char value[1024]={};
        if(clGetDeviceInfo(dev,field,sizeof value,value,nullptr)!=CL_SUCCESS) return 0;
        key<<'\n'<<value;
    }
    for(auto field : {CL_DEVICE_GLOBAL_MEM_SIZE,CL_DEVICE_MAX_MEM_ALLOC_SIZE}) {
        cl_ulong bytes=0;
        if(clGetDeviceInfo(dev,field,sizeof bytes,&bytes,nullptr)!=CL_SUCCESS) return 0;
        key<<' '<<bytes;
    }
    for(auto shape : {r->image,r->base,r->smooth})
        key<<'\n'<<shape[0]<<'x'<<shape[1]<<'x'<<shape[2];
    const std::string record=key.str()+"\n";
    // A stable short filename; collisions are checked against the full record.
    std::uint64_t id=14695981039346656037ULL;
    for(unsigned char byte:record) id=(id^byte)*1099511628211ULL;
    const auto path=dir/("grid-"+std::to_string(id)+".txt");
    if(action==CL_GRID_LOOKUP) {
        std::ifstream in(path,std::ios::binary);
        std::string data(record.size(),'\0');
        return in.read(data.data(),data.size()) && data==record && in.peek()==EOF;
    }
    if(action==CL_GRID_DROP) return fs::remove(path);
    // Publish only a complete record. Failure to persist is nonfatal.
    fs::create_directories(dir);
    auto temp=path;
    temp+="."+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".tmp";
    std::ofstream out(temp,std::ios::binary);
    if(!out) return 0;
    out<<record;
    out.close();
    std::error_code ec;
    if(out) fs::rename(temp,path,ec);
    if(out && !ec) return 1;
    fs::remove(temp,ec);
    return 0;
} catch(...) {
    // No filesystem or allocation exception may escape through the C ABI.
    return 0;
}

// The C kernels borrow cl_mem. The owner releases exactly one reference,
// including when the containing environment is destroyed before a normal drop.
template<class T> struct OpenClBuffer {
    cl_mem handle=nullptr;
    std::unique_ptr<OpenClBuffer> next;
    OpenClBuffer()=default;
    OpenClBuffer(const OpenClBuffer &)=delete;
    OpenClBuffer &operator=(const OpenClBuffer &)=delete;
    ~OpenClBuffer() { if(handle) clReleaseMemObject(handle); }
    cl_int reset() { return clReleaseMemObject(std::exchange(handle,nullptr)); }
};

// A tile has few simultaneous allocations. A short list avoids rehashing
// and throwing container operations at the C ABI boundary.
struct OpenClBuffers {
    using Block=OpenClBuffer<std::byte>;
    std::unique_ptr<Block> head;
};

// VkFFT's headers stay in the C translation unit. The application storage
// lives in its environment, but only a successful initialization is adopted.
struct VkFftPlan {
    void *app=nullptr;
    void (*destroy)(void *)=nullptr;
    void reset() { if(app) destroy(std::exchange(app,nullptr)); }
    ~VkFftPlan() { reset(); }
};

struct OpenClContext {
    VkFftPlan plan;
    struct Kernel {
        clu_kernel_t pair{};
        std::unique_ptr<Kernel> next;
        ~Kernel() {
            if(pair.kernel) clReleaseKernel(pair.kernel);
            if(pair.program) clReleaseProgram(pair.program);
        }
    };
    cl_context context;
    cl_command_queue queue=nullptr;
    OpenClBuffers buffers;
    std::unique_ptr<Kernel> kernels;
    explicit OpenClContext(cl_context c):context(c) {}
    ~OpenClContext() {
        // Finish pending uses before releasing dependent objects.
        if(queue) clFinish(queue);
        plan.reset();
        kernels.reset();
        buffers.head.reset();
        if(queue) clReleaseCommandQueue(queue);
        clReleaseContext(context);
    }
};

OpenClContext *dw_cl_adopt(cl_context c,cl_device_id device,cl_command_queue *queue,
                           OpenClBuffers **buffers,cl_int *error)
{
    std::unique_ptr<OpenClContext> owner(new(std::nothrow) OpenClContext(c));
    if(!owner) {
        clReleaseContext(c);
        *error=CL_OUT_OF_HOST_MEMORY;
        return nullptr;
    }
    owner->queue=clCreateCommandQueue(c,device,0,error);
    if(!owner->queue) return nullptr;
    *queue=owner->queue;
    *buffers=&owner->buffers;
    return owner.release();
}

clu_kernel_t *dw_cl_kernel(OpenClContext *owner)
{
    auto *node=new(std::nothrow) OpenClContext::Kernel;
    if(!node) return nullptr;
    node->next=std::move(owner->kernels);
    owner->kernels.reset(node);
    return &node->pair;
}
void dw_cl_close(OpenClContext *owner) { delete owner; }
void dw_cl_plan_take(OpenClContext *owner,void *app,void (*destroy)(void *))
{
    owner->plan.destroy=destroy;
    owner->plan.app=app;
}

cl_mem dw_cl_buffer(OpenClBuffers *pool,cl_context context,cl_mem_flags flags,
                    size_t bytes,void *host,cl_int *error)
{
    std::unique_ptr<OpenClBuffers::Block> block(new(std::nothrow) OpenClBuffers::Block);
    if(!block) { *error=CL_OUT_OF_HOST_MEMORY; return nullptr; }
    block->handle=clCreateBuffer(context,flags,bytes,host,error);
    if(!block->handle) return nullptr;
    block->next=std::move(pool->head);
    pool->head=std::move(block);
    return pool->head->handle;
}

cl_int dw_cl_release(OpenClBuffers *pool,cl_mem handle)
{
    for(auto *p=&pool->head;*p;p=&(*p)->next) {
        if((*p)->handle!=handle) continue;
        auto block=std::move(*p);
        *p=std::move(block->next);
        return block->reset();
    }
    return CL_INVALID_MEM_OBJECT;
}
