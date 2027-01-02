#include "host_volume.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>

// Keep C99 restrict and C linkage local to the legacy imaging headers.
#define restrict __restrict
extern "C" {
#include "dw.h"
#include "fim.h"
#include "tiling.h"
#include "dw_version.h"
}
#undef restrict
#include "pipeline_internal.h"
#ifdef DW_CUDA
#include "shb_cuda.h"
#endif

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

// Cropping may replace and free its input. Hand over the FIM allocation
// exactly once, never the caller's buffer or the CUDA shared tile kernel.
class PsfModel {
    HostVolume<float> pixels;
    dw_opts *s;
public:
    explicit PsfModel(dw_opts *opts):s(opts) {}
    void copy(const float *data,int64_t x,int64_t y,int64_t z) {
        if(!data || !pixels.allocate(VolumeShape::from(x,y,z))) {
            fprintf(stderr,"Invalid PSF dimensions or buffer\n");
            std::exit(EXIT_FAILURE);
        }
        std::memcpy(pixels.data(),data,pixels.bytes());
    }
    void load() {
        const auto name=s->input_psf?"PSF buffer":s->psfFile;
        if(s->verbosity>0) printf("Reading %s\n",name);
        if(s->input_psf) {
            const auto &d=s->input_psf_size;
            copy(s->input_psf,d.M,d.N,d.P);
        } else {
            int64_t x=0,y=0,z=0;
            float *data=fim_imread(name,nullptr,&x,&y,&z,s->verbosity);
            if(!pixels.take_fim(data,VolumeShape::from(x,y,z))) {
                fim_free(data);
                fprintf(stderr,"Failed to open %s\n",name);
                std::exit(EXIT_FAILURE);
            }
        }
        auto d=pixels.shape();
        if(s->verbosity>4 && d.x>9) {
            printf("image data: ");
            for(int i=0;i<10;i++) printf("%f ",pixels.data()[i]);
            printf("\n");
        }
        if(!fim_maxAtOrigo(pixels.data(),d.x,d.y,d.z)) {
            if(s->verbosity>0) printf("Warning: The PSF is not centered!\n");
            fprintf(s->log," ! The PSF is not centered\n");
        }
    }
    float *prepare(int64_t m,int64_t n,int64_t p,int64_t *x,int64_t *y,int64_t *z,bool tile) {
        auto d=pixels.shape();
        *x=d.x; *y=d.y; *z=d.z;
        fim_normalize_sum1(pixels.data(),*x,*y,*z);
        auto cropped=psf_autocrop(pixels.release(),x,y,z,m,n,p,s);
        // A global crop must stay unmodified until the planner has selected
        // its spectrum. A private tile copy goes directly to the backend.
        if(tile) fim_normalize_sum1(cropped,*x,*y,*z);
        return cropped;
    }
};

float *prepare_psf(dw_opts *s,int64_t m,int64_t n,int64_t p,int64_t *x,int64_t *y,int64_t *z)
{
    PsfModel model(s);
    model.load();
    return model.prepare(m,n,p,x,y,z,false);
}

float *dw_tile_psf(dw_opts *s,const float *data,int64_t m,int64_t n,int64_t p,
                   int64_t *x,int64_t *y,int64_t *z)
{
    PsfModel model(s);
    model.copy(data,*x,*y,*z);
    return model.prepare(m,n,p,x,y,z,true);
}

// Both paths present the same contract: consume a completed tile before
// another job uses the workspace, then publish the finished raw volume.
class TileAssembler {
    dw_opts *s;
    tiling *layout;
    const char *target;
    struct timespec stamp{};
public:
    TileAssembler(dw_opts *opts,tiling *t,const char *path,const float *psf,
                  int64_t x,int64_t y,int64_t z):s(opts),layout(t),target(path) {
        profile_host(s,&stamp,nullptr);
#ifdef DW_CUDA
        if(s->method==DW_METHOD_SHBCUDA) {
            s->cuda_assembly=try_assembly(s,t,psf,x,y,z);
            s->cuda_tile_count=t->nTiles;
            fprintf(s->log,"CUDA tile assembly: %s\n",s->cuda_assembly?"resident":"disk");
        }
#else
        (void)psf; (void)x; (void)y; (void)z;
#endif
        if(!s->cuda_assembly) {
            if(s->verbosity>1) printf("Initializing %s to 0\n",target);
            fsetzeros(target,VolumeShape::from(t->M,t->N,t->P).bytes<float>());
        }
        profile_host(s,&stamp,"target_init");
    }
    TileAssembler(const TileAssembler &)=delete;
    ~TileAssembler() {
#ifdef DW_CUDA
        // An unfinished accumulator must not be flushed as a complete image.
        if(s->cuda_assembly) gpu_assembly_discard(&s->cuda_assembly);
#endif
        s->cuda_tile_count=0;
    }
    void add(int index,float *pixels,VolumeShape shape) {
#ifdef DW_CUDA
        if(s->cuda_assembly) {
            const auto *t=layout->tiles[index];
            profile_host(s,&stamp,nullptr);
            gpu_assembly_add(s->cuda_assembly,s->cuda_plans,t->pos,t->xpos,s->offset,s->cuda_profile);
            profile_host(s,&stamp,"assemble");
            return;
        }
#endif
        HostVolume<float> tile;
        if(!tile.take_fim(pixels,shape)) {
            fim_free(pixels);
            fprintf(stderr,"Missing reconstructed tile %d\n",index+1);
            std::exit(EXIT_FAILURE);
        }
        if(s->offset>0) {
            fim_add_scalar(tile.data(),tile.size(),-s->offset);
            fim_project_positive(tile.data(),tile.size());
        }
        if(s->verbosity>1) printf("Saving tile to disk\n");
        profile_host(s,&stamp,nullptr);
        tiling_put_tile_raw(layout,index,target,tile.data());
        profile_host(s,&stamp,"assemble");
    }
    void finish() {
#ifdef DW_CUDA
        if(s->cuda_assembly) {
            profile_host(s,&stamp,nullptr);
            gpu_assembly_finish(std::exchange(s->cuda_assembly,nullptr),target);
            profile_host(s,&stamp,"assembly_flush");
        }
#endif
    }
};

// Preserve serial order for deterministic blending and workspace reuse.
class TileScheduler {
    dw_opts *s;
    tiling *T;
    ftif_t *ftif;
    const char *raw_source;
    TileAssembler &assembler;
    struct timespec stamp{};
public:
    TileScheduler(dw_opts *opts,tiling *layout,ftif_t *tif,const char *src,TileAssembler &sink)
        :s(opts),T(layout),ftif(tif),raw_source(src),assembler(sink) {}
    void run(float *psf,int64_t pM,int64_t pN,int64_t pP) {
        const int count=s->onetile==1?1:T->nTiles;
        if(s->onetile==1) {
            fprintf(s->log,"DEBUG: only the first tile to be deconvolved\n");
            printf("DEBUG: only the first tile to be deconvolved\n");
        }
        for(int tt=0;tt<count;tt++) {
            if(s->verbosity>0) {
                printf("-> Processing tile %d / %d\n",tt+1,T->nTiles);
                fprintf(s->log,"-> Processing tile %d / %d\n",tt+1,T->nTiles);
            }
            const auto *dims=T->tiles[tt]->xsize;
            const auto [m,n,p]=VolumeShape::from(dims[0],dims[1],dims[2]);
            HostVolume<float> input;
            profile_host(s,&stamp,nullptr);
            float *pixels=tiling_get_tile_raw(T,tt,raw_source);
            if(!input.take_fim(pixels,{m,n,p})) {
                fim_free(pixels);
                fprintf(stderr,"Invalid input tile %d\n",tt+1);
                std::exit(EXIT_FAILURE);
            }
            profile_host(s,&stamp,"extract");
            if(s->verbosity>10) {
                char path[64];
                std::snprintf(path,sizeof path,"tile%03d.tif",tt);
                fim_tiff_write(ftif,path,input.data(),nullptr,m,n,p);
            }
            int64_t x=pM,y=pN,z=pP;
            float *kernel=nullptr;
#ifdef DW_CUDA
            // Borrow a global CUDA kernel only when the padded grid can
            // represent it. Otherwise the backend consumes a private copy.
            if(s->method==DW_METHOD_SHBCUDA && s->nIter!=0 &&
               fits_global_psf(m,n,p,x,y,z,s->borderQuality)) {
                kernel=psf;
                s->cuda_tile_psf=psf;
            }
#endif
            if(!kernel) kernel=dw_tile_psf(s,psf,m,n,p,&x,&y,&z);
            if(s->offset>0) fim_add_scalar(input.data(),input.size(),s->offset);
            float *result=s->fun(input.data(),m,n,p,kernel,x,y,z,s);
            s->cuda_tile_psf=nullptr;
            input.reset();
            assembler.add(tt,result,{m,n,p});
        }
    }
};

void dw_schedule_tiles(dw_opts *s,tiling *layout,ftif_t *tif,const char *src,
                       const char *dst,float *psf,int64_t x,int64_t y,int64_t z)
{
    TileAssembler assembler(s,layout,dst,psf,x,y,z);
    TileScheduler(s,layout,tif,src,assembler).run(psf,x,y,z);
    assembler.finish();
}

// Borrow pixels and metadata only for the write. Buffer clients own a copy;
// tiled jobs stream from raw storage without a second full-size volume.
struct OutputWriter {
    dw_opts *s;
    int64_t M,N,P;

    int volume(float *out,ttags *tags) const {
        if(!out) return EXIT_FAILURE;
        const size_t count=size_t(M)*N*P;
        if(s->outFile) {
            struct timespec stamp;
            profile_host(s,&stamp,nullptr);
            double percent=100*get_nbg(out,count,s->bg)/count;
            fprintf(s->log,"%f%% pixels at bg level in the output image.\n",percent);
            if(s->verbosity>1)
                printf("%f%% pixels at bg level in the output image.\nWriting to %s\nOutformat: %d\n",
                       percent,s->outFile,s->outFormat);
            std::unique_ptr<char,decltype(&free)> dump(
                s->iterdump ? gen_iterdump_name(s,s->nIter) : nullptr,free);
            const char *name=dump ? dump.get() : s->outFile;
            if(s->outFormat==32) {
                fim_imwrite_f32(name,out,tags,M,N,P);
            } else {
                // Dumps scale independently. Do not change the job's scale.
                float scale=s->iterdump || s->scaling<=0 ?
                    scaling_for_u16(out,count) : s->scaling;
                if(!s->iterdump) {
                    s->scaling=scale;
                    fprintf(s->log,"scaling: %f\n",scale);
                }
                fim_imwrite_u16(name,out,tags,M,N,P,scale);
            }
            profile_host(s,&stamp,"output");
        }
        if(s->write_result_to_buffer) {
            s->result=static_cast<float *>(malloc(count*sizeof(float)));
            if(!s->result) return EXIT_FAILURE;
            memcpy(s->result,out,count*sizeof(float));
            s->result_size.M=M;
            s->result_size.N=N;
            s->result_size.P=P;
        }
        return EXIT_SUCCESS;
    }

    void raw(ftif_t *ftif,const char *raw_target) const {
        if(s->verbosity > 2)
        {
            printf("converting %s to %s\n", raw_target, s->outFile);
        }

        if(s->outFormat == 32)
        {
            s->scaling = 1;
        } else {
            if(s->scaling <= 0)
            {
                float rawmax = raw_file_single_max(ftif, raw_target, (size_t) M * (size_t) N * (size_t) P );
                if(rawmax > 0)
                {
                    s->scaling = 65535/rawmax;
                }
            }
        }
        fprintf(s->log, "scaling: %f\n", s->scaling);

        if(npyfilename(s->outFile))
        {
            if(raw_to_npio(s->outFile, raw_target, M, N, P,
                           s->outFormat,
                           s->scaling))
            {
                fprintf(stderr, "Error converting %s to %s\n", s->outFile, raw_target);
                exit(EXIT_FAILURE);
            }

        } else {
            if(s->outFormat == 32)
            {
                fim_tiff_imwrite_f32_from_raw(ftif, s->outFile,
                                              M, N, P,
                                              raw_target, s->imFile);
            } else {
                fim_tiff_imwrite_u16_from_raw(ftif, s->outFile,
                                              M, N, P,
                                              raw_target, s->imFile,
                                              s->scaling);
            }
        }

        if(s->verbosity > 1)
        {
            printf("conversion done\n");
        }
    }
};

int dw_write_volume(dw_opts *s,float *out,ttags *tags,int64_t m,int64_t n,int64_t z)
{
    return OutputWriter{s,m,n,z}.volume(out,tags);
}

void dw_write_raw(dw_opts *s,ftif_t *tif,const char *path,int64_t m,int64_t n,int64_t z)
{
    OutputWriter{s,m,n,z}.raw(tif,path);
}
