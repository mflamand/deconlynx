#include "method_shb_cl2.h"
#include "opencl_iteration.h"
#include "dw_util.h"

/* Still work to do before this can be enabled */
#define use_inplace_clfft 1


//#define here(x) printf("%s %s %d\n", __FILE__, __FUNCTION__, __LINE__);
#define here(x) ;


static void fimcl_to_tiff(ftif_t * ftif, fimcl_t * I_gpu, char * filename)
{
    float * I = fimcl_download(I_gpu);
    printf("Writing to %s\n", filename);
    fim_tiff_write_float(ftif, filename, I, NULL, I_gpu->M, I_gpu->N, I_gpu->P);
    fim_free(I);
}

static fimcl_t  *
fft_block_of_ones(clu_env_t * clu,
                  const int64_t M, const int64_t N, const int64_t P,
                  const int64_t wM, const int64_t wN, const int64_t wP)
{
    /* Return the fft of an image that is 1 in MNP and 0 outside
     * M, N, P is the dimension of the microscopic image
     */

    assert(wM >= M); assert(wN >= N); assert(wP >= P);

    float * one = fim_zeros(wM*wN*wP);

#pragma omp parallel for shared(one) collapse(2)
    for(int64_t cc = 0; cc < P; cc++) {
        for(int64_t bb = 0; bb < N; bb++) {
            for(int64_t aa = 0; aa < M; aa++) {
                one[aa + wM*bb + wM*wN*cc] = 1;
            }
        }
    }

    fimcl_t * gOne = fimcl_new(clu, fimcl_real, one, wM, wN, wP);
    fim_free(one);
#if use_inplace_clfft
    fimcl_fft_inplace(gOne);
    fimcl_t * gfOne = gOne;
    gOne = NULL;
#else
    fimcl_t * gfOne = fimcl_fft(gOne);
    fimcl_free(gOne);
#endif
    return gfOne;
}

fimcl_t * create_initial_W(clu_env_t * clu,
                           size_t M, size_t N, size_t P,
                           size_t wM, size_t wN, size_t wP,
                           fimcl_t * fft_PSF_gpu)
{

    here();
    fimcl_t * fft_block_ones_gpu =
        fft_block_of_ones(clu, M, N, P, wM, wN, wP);
    here();
    fimcl_t * W_pre_gpu =
        fimcl_convolve_conj(fft_block_ones_gpu,
                            fft_PSF_gpu,
                            CLU_KEEP_2ND);
    fft_block_ones_gpu = NULL; // freed already
    here();

    //TODO: Don't download and upload, do it directly on the GPU.
    // took 0.2 s for a job of size 2240x2240x25 (total time with 15 iter 5.1 s)


    float * W_pre = fimcl_download(W_pre_gpu);
    fimcl_free(W_pre_gpu);
    here();

    const size_t wMNP = wM*wN*wP;

    /* Sigma in Bertero's paper, introduced for Eq. 17 */
    float sigma = 0.01;
#pragma omp parallel for shared(W_pre)
    for(size_t kk = 0; kk<wMNP; kk++)
    {
        if(W_pre[kk] > sigma)
        {
            W_pre[kk] = 1.0/W_pre[kk];
        } else {
            W_pre[kk] = 0;
        }
    }

    fimcl_t * W_gpu = fimcl_new(clu, fimcl_real, W_pre, wM, wN, wP);

    fim_free(W_pre);
    return W_gpu;
}

float iter_shb_cl2(fimcl_t ** _xp_gpu, // Output, f_(t+1)
                   fimcl_t * restrict im_gpu, // as above, on GPU
                   fimcl_t * restrict fft_psf_gpu,
                   fimcl_t * restrict pk_gpu, // p_k, estimation of the gradient
                   fimcl_t * W_gpu, // Bertero Weights
                   const dw_opts * s)
{
    fimcl_t * xp_gpu = _xp_gpu[0];
    fimcl_free(xp_gpu);

    fimcl_t * fft_pk_gpu = fimcl_fft(pk_gpu); // Pk -> fft_pk_gpu
    fimcl_t * gy = fimcl_convolve(fft_pk_gpu, fft_psf_gpu, CLU_KEEP_2ND);
    fft_pk_gpu = NULL;

    putdot(s);

    here();

    // The device reduction implements I-divergence only. Never label its
    // value as MSE or use it to stop an MSE run. Read back only on opt-in.
    float error;
    if(s->metric==DW_METRIC_MSE) {
        float *prediction=fimcl_download(gy);
        float *observed=fimcl_download(im_gpu);
        error=getError(prediction,observed,im_gpu->M,im_gpu->N,im_gpu->P,
                       gy->M,gy->N,gy->P,s->metric);
        fim_free(observed);
        fim_free(prediction);
    } else {
        error=fimcl_error_idiv(gy,im_gpu);
    }

    putdot(s);
    here();
    /* Y = I./Y */
    fimcl_update_y(gy, im_gpu);
    putdot(s);
    here();
    fimcl_t * _Y = gy;

#if use_inplace_clfft
    fimcl_fft_inplace(_Y);
    fimcl_t * Y = _Y;
#else
    fimcl_t * Y = fimcl_fft(_Y);
    fimcl_free(_Y);
#endif
    here();
    // gx = Y * cK, Y is freed
    // could be done inplace
    fimcl_t * gx = fimcl_convolve_conj(Y, fft_psf_gpu, CLU_KEEP_2ND);
    Y = NULL;
    putdot(s);

    fimcl_real_mul_inplace(pk_gpu, gx); // gx = gpk .* gx
    fimcl_free(pk_gpu);

    if(W_gpu != NULL)
    {
        // gx = gx .* W_gpu
        fimcl_real_mul_inplace(W_gpu, gx);
    }

    // gx[kk] < s->bg ? gx[kk] = s->bg : 0;
    if(s->positivity) fimcl_positivity(gx, s->bg);

    _xp_gpu[0] = gx;
    return error;
}



static float resident_step(void *opaque,double alpha)
{
    OpenClJob *j=opaque;
    fimcl_t *p=fimcl_new(j->clu,fimcl_real,NULL,j->a,j->b,j->c);
    fimcl_shb_update(p,j->current,j->previous,alpha);
    fimcl_positivity(p,j->s->bg);
    putdot(j->s);
    // The device update consumes the previous and extrapolated buffers.
    float error=iter_shb_cl2(&j->previous,j->image_gpu,j->psf,p,j->weights_gpu,j->s);
    fimcl_t *next=j->previous;
    j->previous=j->current;
    j->current=next;
    putdot(j->s);
    return error;
}

float * deconvolve_shb_cl2(float * restrict im,
                           const int64_t M, const int64_t N, const int64_t P,
                           float * restrict psf,
                           const int64_t pM, const int64_t pN, const int64_t pP,
                           dw_opts * s)
{


    if(s->verbosity > 0)
    {
#if use_inplace_clfft
        printf("Deconvolving using shbcl2 (using inplace)\n");
#else
        printf("Deconvolving using shbcl2\n");
#endif
    }

    fprintf(s->log, "Deconvolving with shbcl2\n");
    struct timespec t_deconvolution_start, t_deconvolution_end;
    dw_gettime(&t_deconvolution_start);
    ftif_t * ftif = fim_tiff_new(s->log, s->verbosity);

    if(s->nIter == 0)
    {
        fim_tiff_destroy(ftif);
        fim_free(psf);
        return fim_copy(im, M*N*P);
    }

    if(s->bg_auto)
    {
        s->bg = fim_min(im, M*N*P);
        s->bg < 1e-2 ? s->bg = 1e-2 : 0;
        if(s->verbosity > 1)
        {
            printf("Setting the background level to %f\n", s->bg);
        }
    }

    if(fim_maxAtOrigo(psf, pM, pN, pP) == 0)
    {
        if(s->verbosity > 0)
        {
            printf(" ! SHBCL2: PSF is not centered!\n");
        }
        if(s->log != stdout)
        {
            fprintf(s->log, " ! SHBCL2: PSF is not centered!\n");
        }
    }

    /* These are the work dimensions, i.e., dimensions
     * that will be used for all FFTs. Will possibly be increased
     * later on if clFFT handle these sizes.
     */

    int64_t wM = M + pM -1;
    int64_t wN = N + pN -1;
    int64_t wP = P + pP -1;

    if(s->borderQuality == 1)
    {
        wM = M + (pM+1)/2;
        wN = N + (pN+1)/2;
        wP = P + (pP+1)/2;
    }

    if(s->borderQuality == 0)
    {
        /* Should we require that pM <= M, etc ? */
        wM = int64_t_max(M, pM);
        wN = int64_t_max(N, pN);
        wP = int64_t_max(P, pP);
    }

#ifndef VKFFT
    /* However, this only works for bg > 0, i.e. if dimensions change
     * under bq==0 the program needs to exit with a large boom!  */
    wM = clu_next_fft_size(wM);
    wN = clu_next_fft_size(wN);
    wP = clu_next_fft_size(wP);
#endif

    if(s->borderQuality == 0)
    {
        if(wM != M || wN != N || wP != P)
        {
            // This is probably not good.
        }
    }

    clu_env_t *clu=NULL;
#ifdef VKFFT
    // Only a weighted transform may change its period. A cache hit skips
    // the known failing base plan, not the device and buffer limit checks.
    ClGridRequest grid={{M,N,P},{wM,wN,wP},{0},s->cl_device,s->borderQuality};
    int cached=0,learn=0;
    if(s->borderQuality>0) {
        for(int i=0;i<3;i++) grid.smooth[i]=clu_next_fft_size(grid.base[i]);
        if(memcmp(grid.base,grid.smooth,sizeof grid.base))
            cached=clu_grid_cache(&grid,CL_GRID_LOOKUP);
    }
    if(cached) {
        fprintf(s->log,"VkFFT grid cache: hit %zux%zux%zu -> %zux%zux%zu\n",
                grid.base[0],grid.base[1],grid.base[2],
                grid.smooth[0],grid.smooth[1],grid.smooth[2]);
        clu=clu_acquire(&s->cl_plan,s->verbosity,s->cl_device,s->log,
                        M,N,P,grid.smooth[0],grid.smooth[1],grid.smooth[2]);
        if(!clu) {
            clu_grid_cache(&grid,CL_GRID_DROP);
            fprintf(s->log,"VkFFT grid cache: rejected; trying original grid\n");
        }
    }
#endif
    if(!clu) clu=clu_acquire(&s->cl_plan,s->verbosity,s->cl_device,s->log,
                             M,N,P,wM,wN,wP);
#ifdef VKFFT
    // At most one attempt per distinct grid, even after a stale hit.
    if(!clu && !cached && s->borderQuality>0 &&
       memcmp(grid.base,grid.smooth,sizeof grid.base)) {
        fprintf(s->log,"VkFFT allocation failed; retrying smooth weighted grid\n");
        clu=clu_acquire(&s->cl_plan,s->verbosity,s->cl_device,s->log,
                        M,N,P,grid.smooth[0],grid.smooth[1],grid.smooth[2]);
        learn=clu!=NULL;
    }
#endif
    if(!clu) {
        if(!s->borderQuality) {
            fprintf(stderr,"VkFFT allocation failed on circular grid; try tiling.\n");
            exit(EXIT_FAILURE);
        }
        fprintf(stderr,"OpenCL FFT allocation failed; try smaller tiles.\n");
        exit(EXIT_FAILURE);
    }
    // Always use the dimensions of the plan that actually succeeded.
    wM=clu->grid[3]; wN=clu->grid[4]; wP=clu->grid[5];
    const size_t wMNP = wM*wN*wP;

    if(s->verbosity > 0)
    {
        printf("image: [%" PRId64 "x%" PRId64 "x%" PRId64 "], "
               "psf: [%" PRId64 "x%" PRId64 "x%" PRId64 "], "
               "job: [%" PRId64 "x%" PRId64 "x%" PRId64 "]\n",
               M, N, P,
               pM, pN, pP,
               wM, wN, wP);
    }




    if(0){
        printf("WARNING: Tests enabled\n");

        printf("-- upload and download -> copy.tif\n");
        {
            fimcl_t * gi = fimcl_new(clu, fimcl_real, im, M, N, P);
            float * _gi = fimcl_download(gi);
            fimcl_free(gi);
            fim_tiff_write_float(ftif, "copy.tif", _gi, NULL, M, N, P);
            fim_free(_gi);
        }

        printf("-> copy_ipFFT_ipIFFT.tif \n");
        {
            fimcl_t * gi = fimcl_new(clu, fimcl_real, im, M, N, P);
            fimcl_fft_inplace(gi);
            fimcl_ifft_inplace(gi);
            float * _gi = fimcl_download(gi);
            fimcl_free(gi);
            fim_tiff_write_float(ftif, "copy_ipFFT_ipIFFT.tif", _gi, NULL, M, N, P);
            fim_free(_gi);
        }


        printf("-- copy_FFT_IFFT.tif \n");
        {
            fimcl_t * gi = fimcl_new(clu, fimcl_real, im, M, N, P);
            fimcl_t * FFTgi = fimcl_fft(gi);
            fimcl_free(gi);
            fimcl_t * IFFT_FFT_gi = fimcl_ifft(FFTgi);
            fimcl_free(FFTgi);
            float * _gi = fimcl_download(IFFT_FFT_gi);
            fimcl_free(IFFT_FFT_gi);
            fim_tiff_write_float(ftif, "copy_FFT_IFFT.tif", _gi, NULL, M, N, P);
            fim_free(_gi);
        }

        printf("-> -- copy_ipFFT_IFFT.tif \n");
        {
            fimcl_t * gi = fimcl_new(clu, fimcl_real, im, M, N, P);
            fimcl_fft_inplace(gi);
            //fimcl_ifft_inplace(gi);
            fimcl_t * igi = fimcl_ifft(gi);
            fimcl_free(gi);
            float * _gi = fimcl_download(igi);
            fimcl_free(igi);
            fim_tiff_write_float(ftif, "copy_ipFFT_IFFT.tif", _gi, NULL, M, N, P);
            fim_free(_gi);
        }

        printf("-- copy_FFT_ipIFFT\n");
        {
            fimcl_t * gi = fimcl_new(clu, fimcl_real, im, M, N, P);
            fimcl_t *Fgi = fimcl_fft(gi);
            fimcl_free(gi);
            fimcl_ifft_inplace(Fgi);
            float * _gi = fimcl_download(Fgi);
            fimcl_free(Fgi);
            fim_tiff_write_float(ftif, "copy_ipFFT_ipIFFT.tif", _gi, NULL, M, N, P);
            fim_free(_gi);
        }


        exit(EXIT_SUCCESS);
    }


    if(s->verbosity > 1)
    {
        // TODO
        // printf("Estimated peak memory usage: %.1f GB\n", wMNP*35.0/1e9);
    }
    fprintf(s->log, "image: [%" PRId64 "x%" PRId64 "x%" PRId64 "]\n"
            "psf: [%" PRId64 "x%" PRId64 "x%" PRId64 "]\n"
            "job: [%" PRId64 "x%" PRId64 "x%" PRId64 "] (%zu voxels)\n",
            M, N, P, pM, pN, pP, wM, wN, wP, wMNP);
    fflush(s->log);


    /* Prepare the PSF */
    // cK : "full size" fft of the PSF
    float * Z = fim_malloc(wMNP*sizeof(float));
    memset(Z, 0, wMNP*sizeof(float));
    /* Insert the psf into the bigger Z */
    fim_insert(Z, wM, wN, wP,
               psf, pM, pN, pP);

    fim_free(psf);
    psf = NULL;

    /* Shift the PSF so that the mid is at (0,0,0) */
    int64_t midM, midN, midP = -1;
    float psf_max = 0;
    fim_argmax_max(Z, wM, wN, wP, &midM, &midN, &midP, &psf_max);

    fim_circshift(Z, wM, wN, wP, -midM, -midN, -midP);
    if(Z[0] != psf_max)
    {
        printf("Something went wrong here, the max of the PSF is in the wrong place\n");
        exit(1);
    }

    if(s->fulldump)
    {
        printf("Dumping to fullPSF.tif\n");
        fim_tiff_write_float(ftif, "fullPSF.tif", Z, NULL, wM, wN, wP);
    }

    fimcl_t * PSF_gpu = fimcl_new(clu, fimcl_real,
                                  Z, wM, wN, wP);
    fim_free(Z);
#if use_inplace_clfft
    fimcl_fft_inplace(PSF_gpu);
    fimcl_t * fft_PSF_gpu = PSF_gpu;
    PSF_gpu = NULL;
#else
    fimcl_t * fft_PSF_gpu = fimcl_fft(PSF_gpu);
    fimcl_free(PSF_gpu);
#endif

    /* Prepare the image */
    fimcl_t * im_gpu = NULL;

    if(s->psf_pass == 0)
    {
        im_gpu = fimcl_new(clu, fimcl_real, im, M, N, P);
    } else {
        printf("Experimental pre-processing path. Don't use. Work in progress.\n");
        /* Leaves some artifacts at the boundaries. FFT-based
           pre-filtering is a tricky path. */
        float * im_full = fim_malloc(wMNP*sizeof(float));
        memset(im_full, 0, wMNP*sizeof(float));
        /* Insert the psf into the bigger Z */
        fim_insert(im_full, wM, wN, wP,
                   im, M, N, P);
        fimcl_t * im_full_gpu = fimcl_new(clu, fimcl_real, im_full, wM, wN, wP);
        fim_free(im_full);
        fimcl_t * fft_im_full_gpu = fimcl_fft(im_full_gpu);
        fimcl_free(im_full_gpu);
        // magic thresholding

        fimcl_preprocess(fft_im_full_gpu, fft_PSF_gpu, s->psf_pass);
        im_full_gpu = fimcl_ifft(fft_im_full_gpu);
        fimcl_free(fft_im_full_gpu);
        float * im_filt = fimcl_download(im_full_gpu);
        fimcl_free(im_full_gpu);
        float * im_filt_cropped = fim_subregion(im_filt, wM, wN, wP, M, N, P);
        fim_free(im_filt);
        im_gpu = fimcl_new(clu, fimcl_real, im_filt_cropped, M, N, P);
        fimcl_to_tiff(ftif, im_gpu, "ifft_fft_input.tif");
        fim_free(im_filt_cropped);
    }

    putdot(s);



    /* Create W_gpu that contains the weights used for the
       boundary handling  */

    fimcl_t * W_gpu = NULL;

    if(s->borderQuality > 0)
    {
        if(s->verbosity > 1)
        {
            printf("Creating weight map for boundary handling\n");
        }
        W_gpu = create_initial_W(clu, M, N, P, wM, wN, wP, fft_PSF_gpu);
    }


    /* Set up the initial guess, x_gpu as well as arrays for the
       previous iterations. p_gpu will be used later on. */

    fimcl_t * x_gpu = NULL;
    fimcl_t * xp_gpu = NULL;

    if(s->start_condition == DW_START_FLAT)
    {
        if(s->verbosity > 1)
        { printf("Start guess: FLAT\n");}
        float sumg = fim_sum(im, M*N*P);
        float * x = fim_constant(wMNP, sumg / (float) wMNP);
        assert(x != NULL);

        x_gpu = fimcl_new(clu, fimcl_real, x, wM, wN, wP);
        xp_gpu = fimcl_copy(x_gpu);
        fim_free(x);
    }

    if(s->start_condition == DW_START_IDENTITY)
    {
        if(s->verbosity > 1)
        { printf("Start guess: IDENTITY\n");}
        float * im_full = fim_malloc(wMNP*sizeof(float));
        memset(im_full, 0, wMNP*sizeof(float));
        /* Insert the psf into the bigger Z */
        fim_insert(im_full, wM, wN, wP,
                   im, M, N, P);
        x_gpu = fimcl_new(clu, fimcl_real, im_full, wM, wN, wP);
        xp_gpu = fimcl_copy(x_gpu);
        fim_free(im_full);
    }

    if(s->start_condition == DW_START_LP)
    {
        if(s->verbosity > 1)
        { printf("Start guess: LP filtered\n");}
        float * im_lp = fim_copy(im, M*N*P);
        fim_gsmooth(im_lp, M, N, P, 8);

        float * im_full = fim_malloc(wMNP*sizeof(float));
        memset(im_full, 0, wMNP*sizeof(float));
        /* Insert the psf into the bigger Z */
        fim_insert(im_full, wM, wN, wP,
                   im_lp, M, N, P);
        fim_free(im_lp);
        x_gpu = fimcl_new(clu, fimcl_real, im_full, wM, wN, wP);
        xp_gpu = fimcl_copy(x_gpu);
        fim_free(im_full);
    }


    if(s->verbosity > 0) {
        printf("Iterating "); fflush(stdout);
    }

    OpenClJob job={.s=s,.ftif=ftif,.clu=clu,.m=M,.n=N,.p=P,.a=wM,.b=wN,.c=wP,
                   .psf=fft_PSF_gpu,.image_gpu=im_gpu,.weights_gpu=W_gpu,
                   .current=x_gpu,.previous=xp_gpu};
    cl_iterate(&job,resident_step);
    x_gpu=job.current;
    xp_gpu=job.previous;
    fimcl_free(fft_PSF_gpu);
    fft_PSF_gpu = NULL;
    fimcl_free(im_gpu);
    im_gpu = NULL;

    // Keep current for readback; only momentum history can be released.
    fimcl_free(xp_gpu);
    xp_gpu = NULL;

    here();
    if(W_gpu != NULL) {
        fimcl_free(W_gpu);
        W_gpu = NULL;
    }


    if(s->verbosity > 0) {
        printf("\n");
    }

    float * out_full = fimcl_download(x_gpu);
    fimcl_free(x_gpu);
    x_gpu = NULL;

    if(s->fulldump)
    {
        printf("Dumping to fulldump.tif\n");
        fim_tiff_write(ftif, "fulldump.tif", out_full, NULL, wM, wN, wP);
    }

    here();

    float * out = fim_subregion(out_full, wM, wN, wP, M, N, P);
    fim_free(out_full);

    here();

    // The run retains the environment, not the tile's images.
#ifdef VKFFT
    // A planned transform alone is not proof that the entire job fits.
    if(learn && clu_grid_cache(&grid,CL_GRID_SAVE))
        fprintf(s->log,"VkFFT grid cache: saved %zux%zux%zu\n",
                grid.smooth[0],grid.smooth[1],grid.smooth[2]);
#endif

    dw_gettime(&t_deconvolution_end);
    float dt_deconvolution = clockdiff(&t_deconvolution_end,
                                       &t_deconvolution_start);
    fprintf(s->log, "Deconvolution took %.2f s\n", dt_deconvolution);
    fim_tiff_destroy(ftif);
    ftif = NULL;
    return out;
}
