#include "opencl_host.h"
#include <cstddef>
#include <memory>
#include <new>
#include <utility>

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
