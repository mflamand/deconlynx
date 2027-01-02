#include "host_volume.hpp"
#include <cmath>
#include <cstring>
#include <memory>
#include <new>

// Keep C99 restrict and C linkage local to the legacy imaging headers.
#define restrict __restrict
extern "C" {
#include "dw.h"
#include "fim.h"
#include "dw_version.h"
}
#undef restrict
#include "pipeline_internal.h"

using deconlynx::HostVolume;
using deconlynx::VolumeShape;

// Probe the extent before layout selection. A tiled run never materializes
// the complete input here. Metadata stays alive through the final write.
struct ImageSource {
    dw_opts *s;
    int64_t m=0,n=0,p=0;
    ttags *tags=ttags_new();
    explicit ImageSource(dw_opts *opts):s(opts) {}
    ImageSource(const ImageSource &)=delete;
    ~ImageSource() { if(tags) ttags_free(&tags); }

    bool probe() {
        if(!tags || bool(s->imFile)==bool(s->input_image)) return false;
        if(s->imFile) {
            if(fim_imread_size(s->imFile,&m,&n,&p)) return false;
            if(s->verbosity>3) printf("Got image info from %s\n",s->imFile);
        } else {
            m=s->input_image_size.M; n=s->input_image_size.N; p=s->input_image_size.P;
        }
        return VolumeShape::from(m,n,p).bytes<float>()!=0;
    }

    float *read() {
        HostVolume<float> image;
        auto shape=VolumeShape::from(m,n,p);
        if(s->imFile) {
            if(s->verbosity>0) printf("Reading %s\n",s->imFile);
            struct timespec stamp{};
            profile_host(s,&stamp,nullptr);
            int64_t x=0,y=0,z=0;
            auto pixels=fim_imread(s->imFile,tags,&x,&y,&z,s->verbosity);
            profile_host(s,&stamp,"input");
            if(x!=m || y!=n || z!=p || !image.take_fim(pixels,shape)) {
                fim_free(pixels);
                return nullptr;
            }
            if(s->verbosity>4) {
                if(m>9) {
                    printf("image data: ");
                    for(int i=0;i<10;i++) printf("%f ",image.data()[i]);
                    printf("\n");
                }
                printf("Done reading\n"); fflush(stdout);
            }
        } else {
            // Preprocessing modifies pixels. Never mutate a caller's buffer.
            if(!image.allocate(shape)) return nullptr;
            std::memcpy(image.data(),s->input_image,image.bytes());
        }
        auto crop=[&](float *pixels,int64_t depth) {
            HostVolume<float> next;
            if(!next.take_fim(pixels,VolumeShape::from(m,n,depth))) {
                fim_free(pixels);
                return false;
            }
            image=std::move(next);
            p=depth;
            return true;
        };
        if(s->auto_zcrop>0) {
            if(s->verbosity>0) printf("Cropping the image to %" PRId64 " x %" PRId64 " x %d\n",m,n,s->auto_zcrop);
            if(s->auto_zcrop>p || !crop(fim_auto_zcrop(image.data(),m,n,p,s->auto_zcrop),s->auto_zcrop))
                return nullptr;
        }
        if(s->zcrop>0) {
            const auto depth=p-2LL*s->zcrop;
            if(s->verbosity>0) printf("Removing %d planes from the top and bottom of the image\n",s->zcrop);
            if(depth<=0 || !crop(fim_zcrop(image.data(),m,n,p,s->zcrop),depth)) return nullptr;
            if(s->verbosity>0) printf("New image size: [%" PRId64 "x %" PRId64 "x %" PRId64 "]\n",m,n,p);
        }
        return image.release();
    }
};

ImageSource *dw_source_open(dw_opts *s,int64_t *m,int64_t *n,int64_t *p)
{
    std::unique_ptr<ImageSource> source(new(std::nothrow) ImageSource(s));
    if(!source || !source->probe()) return nullptr;
    *m=source->m; *n=source->n; *p=source->p;
    return source.release();
}
float *dw_source_read(ImageSource *source,int64_t *p)
{
    auto result=source->read();
    *p=source->p;
    return result;
}
ttags *dw_source_tags(ImageSource *source,ftif_t *ftif)
{
    char software[]="deconwolf " deconwolf_version;
    ttags_set_software(ftif,source->tags,software);
    return source->tags;
}
void dw_source_close(ImageSource *source) { delete source; }
