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

OpenClBuffers *dw_cl_buffers_new() { return new(std::nothrow) OpenClBuffers; }
void dw_cl_buffers_free(OpenClBuffers *pool) { delete pool; }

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
