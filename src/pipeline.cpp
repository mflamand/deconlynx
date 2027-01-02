#include "host_volume.hpp"
#include "deconlynx.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <tuple>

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

// One scope per job. All normal and recoverable error returns release
// image storage before dropping backend plans and closing the job log.
class ReconstructionPipeline final {
    using Pixels=std::unique_ptr<float,decltype(&fim_free)>;
    dw_opts *s;
    int padding,limit;
    struct timespec start{};
    int status=EXIT_FAILURE;

    int reconstruct() {
        std::unique_ptr<ftif_t,decltype(&fim_tiff_destroy)> tif(
            fim_tiff_new(stdout,s->verbosity),fim_tiff_destroy);
        ImageSource source(s);
        if(!tif || !source.probe()) {
            fprintf(stderr,"Invalid image source: %s\n",s->imFile?s->imFile:"buffer");
            return EXIT_FAILURE;
        }
        auto [M,N,P]=std::make_tuple(source.m,source.n,source.p);
        if(s->verbosity>1)
            printf("Image dimensions: %" PRId64 " x %" PRId64 " x %" PRId64 "\n",M,N,P);
        Pixels psf(nullptr,fim_free),im(nullptr,fim_free);
        int64_t x=0,y=0,z=0;
        auto prepare=[&] { psf.reset(prepare_psf(s,M,N,P,&x,&y,&z)); };
#ifdef DW_CUDA
        // Cropping changes the grid. Defer layout until the new depth is known.
        bool cuda=s->method==DW_METHOD_SHBCUDA && s->nIter!=0;
        bool automatic=cuda && limit<0;
        bool crop=s->zcrop>0 || s->auto_zcrop>0;
        if(cuda && s->cuda_fft_auto && s->borderQuality>0)
            gpu_fft_image(&s->cuda_choices,M,N,P,s->tiling_padding);
        auto layout=[&] {
            struct timespec stamp{};
            profile_host(s,&stamp,nullptr);
            int side=cuda_layout(s,M,N,P,psf.get(),x,y,z);
            profile_host(s,&stamp,"layout");
            return side;
        };
        if(automatic && !crop) {
            prepare();
            s->tiling_maxSize=layout();
        }
#endif
        int side=s->tiling_maxSize;
        bool tiled=side>0 && (M>side || N>side);
        if(!tiled) {
            im.reset(source.read());
            P=source.p;
            if(!im || dw_validate_pixels(s,im.get(),M,N,P)) return EXIT_FAILURE;
        }
        char software[]="deconwolf " deconwolf_version;
        ttags_set_software(tif.get(),source.tags,software);
        if(!psf) prepare();
#ifdef DW_CUDA
        if(automatic && crop) layout();
#endif
        if(s->verbosity>0 && s->outFile) printf("Output: %s(.log.txt)\n",s->outFile);
        if(tiled) {
            if(!s->imFile || !s->outFile || s->write_result_to_buffer) return EXIT_FAILURE;
            if(s->flatfieldFile) {
                dw_print_warning(stdout);
                printf("Flat-field correction can't be used in tiled mode\n");
            }
            if(s->method==DW_METHOD_SHBCUDA && s->nIter!=0) {
                fim_normalize_sum1(psf.get(),x,y,z);
                fprintf(s->log,"CUDA global PSF: %" PRId64 "x%" PRId64 "x%" PRId64 "\n",x,y,z);
            }
            return deconvolve_tiles(M,N,P,psf.get(),x,y,z,s);
        }

        // A retained CUDA spectrum already represents normalized pixels.
#ifdef DW_CUDA
        if(!automatic || !gpu_has_spectrum(s->cuda_plans))
#endif
            fim_normalize_sum1(psf.get(),x,y,z);
        if(s->flatfieldFile && flatfieldCorrection(s,im.get(),M,N,P)) return EXIT_FAILURE;
        prefilter(s,im.get(),M,N,P,psf.get(),x,y,z);
        if(s->offset>0) fim_add_scalar(im.get(),M*N*P,s->offset);
        // Kernels consume the PSF but only borrow the private image copy.
        Pixels out(s->fun(im.get(),M,N,P,psf.release(),x,y,z,s),fim_free);
        im.reset();
        return OutputWriter{s,M,N,P}.volume(out.get(),source.tags);
    }
public:
    explicit ReconstructionPipeline(dw_opts *job)
        :s(job),padding(job->tiling_padding),limit(job->tiling_maxSize) {
        dw_job_begin(s,&start);
    }
    ReconstructionPipeline(const ReconstructionPipeline &)=delete;
    ~ReconstructionPipeline() { dw_job_end(s,&start,padding,limit,status); }
    int run() { return status=reconstruct(); }
};

int dw_run(dw_opts *s)
{
    if(!s || !s->fun || (!s->log && !s->logFile)) return EXIT_FAILURE;
    return ReconstructionPipeline(s).run();
}

// This small facade keeps compiler-dependent dw_opts and allocator details
// private. No fabricated argv, input files, or global getopt state.
int dl_reconstruct(dl_volume image,dl_volume psf,int iterations,int gpu,float **output)
{
    if(!output) return EXIT_FAILURE;
    *output=nullptr;
    auto valid=[](dl_volume v) {
        return v.data && VolumeShape::from(v.x,v.y,v.z).bytes<float>()!=0;
    };
    if(!valid(image) || !valid(psf) || iterations<0 || (gpu!=0 && gpu!=1))
        return EXIT_FAILURE;
    double sum=0;
    for(size_t i=0;i<size_t(psf.x)*psf.y*psf.z;++i) {
        if(!std::isfinite(psf.data[i]) || psf.data[i]<0) return EXIT_FAILURE;
        sum+=psf.data[i];
    }
    if(sum<=0) return EXIT_FAILURE;
    for(size_t i=0;i<size_t(image.x)*image.y*image.z;++i)
        if(!std::isfinite(image.data[i]) || image.data[i]<0) return EXIT_FAILURE;
    // Legacy routines require a FILE sink. Do not write a log or require
    // permission to create a temporary file in the Windows drive root.
    auto close_log=[](FILE *f){ fclose(f); };
#ifdef _WIN32
    FILE *sink=nullptr;
    if(fopen_s(&sink,"NUL","w")) return EXIT_FAILURE;
#else
    FILE *sink=fopen("/dev/null","w");
#endif
    std::unique_ptr<FILE,decltype(close_log)> log(sink,close_log);
    if(!log) return EXIT_FAILURE;
    dw_opts *s=dw_opts_new();
    s->verbosity=0;
    s->log=log.get();
    s->leave_log_open=1;
    // Both stages copy borrowed inputs before any in-place operation.
    s->input_image=const_cast<float *>(image.data);
    s->input_psf=const_cast<float *>(psf.data);
    s->input_image_size.M=image.x; s->input_image_size.N=image.y; s->input_image_size.P=image.z;
    s->input_psf_size.M=psf.x; s->input_psf_size.N=psf.y; s->input_psf_size.P=psf.z;
    s->write_result_to_buffer=1;
    s->tiling_maxSize=0;
    s->iter_type=DW_ITER_FIXED;
    s->nIter=iterations;
    s->nIter_auto=0;
    s->fftw3_planning=FFTW_ESTIMATE;
    if(gpu && iterations) dw_opts_enable_gpu(s);
    int rc=dw_opts_validate_and_init(s)==dw_ok ? dw_run(s) : EXIT_FAILURE;
    if(!rc && s->result) *output=s->result;
    else { free(s->result); rc=EXIT_FAILURE; }
    dw_opts_free(&s);
    return rc;
}

void dl_free(float *pixels) { free(pixels); }

void dw_write_raw(dw_opts *s,ftif_t *tif,const char *path,int64_t m,int64_t n,int64_t z)
{
    OutputWriter{s,m,n,z}.raw(tif,path);
}
