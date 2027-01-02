#include "method_shb.h"
#include "shb_host.h"
#include "dw_util.h"


#include "fim.h"
#include "fft.h"
#ifdef DW_CUDA
#include "shb_cuda.h"
#endif

//#define here() printf("\n%s %s %d\n", __FILE__, __FUNCTION__, __LINE__);
#define here() ;

static float iter_shb(dw_fft * ff,
    float ** xp, // Output, f_(t+1)
    const float * restrict im, // Input image
    fftwf_complex * restrict cK, // fft(psf)
    float * restrict pk, // p_k, estimation of the gradient
    float * restrict W, // Bertero Weights
    const int64_t wM, const int64_t wN, const int64_t wP, // expanded size
    const int64_t M, const int64_t N, const int64_t P, // input image size
    const dw_opts * s, dw_metric metric)
{
    const size_t wMNP = wM*wN*wP;

    fftwf_complex * Pk = fft(ff, pk, wM, wN, wP);

    putdot(s);
    float * y = fft_convolve_cc_f2(ff, cK, Pk, wM, wN, wP); // Pk is freed

    float error = getError(y, im, M, N, P, wM, wN, wP, metric);
    putdot(s);


    const double mindiv = 1e-6; /* Smallest allowed divisor */
#pragma omp parallel for shared(y, im) collapse(2)
    for(size_t cc =0; cc < (size_t) wP; cc++){
        for(size_t bb = 0; bb < (size_t) wN; bb++){
            for(size_t aa = 0; aa < (size_t) wM; aa++){
                size_t yidx = aa + bb*wM + cc*wM*wN;
                size_t imidx = aa + bb*M + cc*M*N;
                if(aa < (size_t) M && bb < (size_t) N && cc < (size_t) P)
                {
                    /* abs and sign */
                    fabs(y[yidx]) < mindiv ? y[yidx] = copysign(mindiv, y[yidx]) : 0;
                    y[yidx] = im[imidx]/y[yidx];
                } else {
                    y[yidx]=0;
                }
            }
        }
    }

    here();
    fftwf_complex * Y = fft_and_free(ff, y, wM, wN, wP);
    here();
    float * x = fft_convolve_cc_conj_f2(ff, cK, Y, wM, wN, wP); // Y is freed
    here();
    /* Eq. 18 in Bertero */
    if(W != NULL)
    {
#pragma omp parallel for shared(x, pk, W)
        for(size_t cc = 0; cc<wMNP; cc++)
        {
            x[cc] *= pk[cc]*W[cc];
        }
    } else {
#pragma omp parallel for shared(x, pk)
        for(size_t cc = 0; cc<wMNP; cc++)
        {
            x[cc] *= pk[cc];
        }
    }
    // The caller's previous-estimate owner retains pk until it takes x.
    here();
    xp[0] = x;
    return error;
}


float * dw_shb_run(float * restrict im,
                       const int64_t M, const int64_t N, const int64_t P,
                       float * restrict psf,
                       const int64_t pM, const int64_t pN, const int64_t pP,
                       dw_opts * s, dw_shb_volumes *host)
{
    /* Validate external sizes before computing expanded dimensions. */
    const size_t input_count=dw_host_count(M,N,P);
    dw_host_count(pM,pN,pP);

    if(s->verbosity > 3)
    {
        printf("deconv_w debug info:\n");
        printf("Will deconvolve an image of size %" PRId64 "x%" PRId64 "x%" PRId64 "\n", M, N, P);
        printf("Using a PSF of size %" PRId64 "x%" PRId64 "x%" PRId64 "\n", pM, pN, pP);
        printf("Output will be of size %" PRId64 "x%" PRId64 "x%" PRId64 "\n", M, N, P);
        printf("psf will be freed\n");
    }


    if(s->verbosity > 1)
    {
        printf("Deconvolving\n");
    }


    if(s->nIter == 0)
    {
        fim_free(psf);
        return fim_copy(im, input_count);
    }


    ftif_t * ftif = fim_tiff_new(s->log, s->verbosity);
    if(s->bg_auto)
    {
        s->bg = shb_auto_background(fim_min(im, M*N*P));
        if(s->verbosity > 1)
        {
            printf("Setting the background level to %f\n", s->bg);
        }
        fprintf(s->log, "Setting the background level to %f\n", s->bg);
    }


    // Freeze the resolved background, not the pre-auto CLI default.
    const ShbParameters params={s->bg,s->alphamax,s->positivity,s->metric,
        s->iter_type,s->iter_type==DW_ITER_FIXED?s->nIter:s->maxiter,
        s->err_abs,s->err_rel};
    dw_iterator_t *it=dw_shb_configure(host->state,&params);

    if(fim_maxAtOrigo(psf, pM, pN, pP) == 0)
    {
        if(s->verbosity > 0)
        {
            printf(" ! SHB: PSF is not centered!\n");
        }
        if(s->log != stdout)
        {
            fprintf(s->log, " ! SHB: PSF is not centered!\n");
        }
    }


    /* This is the work dimensions, i.e., dimensions
     * that will be used for all FFTs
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
        wM = int64_t_max(M, pM);
        wN = int64_t_max(N, pN);
        wP = int64_t_max(P, pP);
    }

#ifdef DW_CUDA
    // Never change the period of a circular convolution. For weighted jobs
    // choose before allocating the PSF, initial guess or boundary mask.
    dw_execution_plan execution={wM,wN,wP,0,0};
    if(s->method==DW_METHOD_SHBCUDA){
        size_t cap=s->cuda_layout_budget?s->cuda_layout_budget:SIZE_MAX;
        int tiles=s->cuda_tile_count?s->cuda_tile_count:1;
        if(!gpu_plan_execution(&execution,&s->cuda_choices,&s->cuda_plans,M,N,P,
                s->borderQuality,s->cuda_fft_auto,cap,tiles,tiles>1?s->tiling_padding:0,
                s->cuda_assembly!=NULL,s->log)){
            fprintf(stderr,"CUDA: no safe work buffer for this grid; reduce tile size or free VRAM\n");
            exit(EXIT_FAILURE);
        }
        wM=execution.a; wN=execution.b; wP=execution.c;
    }
#endif
    /* Total number of pixels */
    const size_t wMNP = dw_host_count(wM,wN,wP);

    if(s->verbosity > 0)
    {
        printf("image: [%" PRId64 "x%" PRId64 "x%" PRId64 "], "
               "psf: [%" PRId64 "x%" PRId64 "x%" PRId64 "], "
               "job: [%" PRId64 "x%" PRId64 "x%" PRId64 "]\n",
             M, N, P, pM, pN, pP, wM, wN, wP);
    }
    if(s->verbosity > 1)
    {
        printf("Estimated peak memory usage: %.1f GB\n", wMNP*35.0/1e9);
    }
    fprintf(s->log, "image: [%" PRId64 "x%" PRId64 "x%" PRId64 "]\n"
            "psf: [%" PRId64 "x%" PRId64 "x%" PRId64 "]\n"
            "job: [%" PRId64 "x%" PRId64 "x%" PRId64 "] (%zu voxels)\n",
            M, N, P, pM, pN, pP, wM, wN, wP, wMNP);
    fflush(s->log);

    dw_fft *ff = NULL;
    fftwf_complex *cK = NULL;
    struct timespec begin, checked, planned, prepared, transformed;
    dw_gettime(&begin);
    int hit = 0;
    int device_psf = 0;
#ifdef DW_CUDA
    dw_psf_key key = {psf,pM,pN,pP};
    // Compare after normalization and cropping. Equal tile sizes alone do not
    // guarantee equal optics. Full dumps still need the padded spatial PSF.
    if(s->method == DW_METHOD_SHBCUDA && !s->fulldump && !getenv("DW_DISABLE_PSF_CACHE"))
        hit = gpu_psf_hit(s->cuda_plans,wM,wN,wP,key);
    // Full dumps need the spatial host volume. Keep FFTW available as a
    // numerical control without changing the iterative CUDA backend.
    device_psf = s->method == DW_METHOD_SHBCUDA && !s->fulldump &&
                 !getenv("DW_DISABLE_CUDA_PSF");
#endif
    dw_gettime(&checked);
    if(!hit && !device_psf)
    {
        ff = dw_fft_new(s->nThreads_FFT, s->verbosity, s->log, wM, wN, wP, s->fftw3_planning);
        dw_gettime(&planned);
        // cK : "full size" fft of the PSF
        float * Z = dw_host_alloc(host->scratch,wM,wN,wP);
        memset(Z, 0, wMNP*sizeof(float));
        /* Insert the psf into the bigger Z */
        fim_insert(Z, wM, wN, wP,
                   psf, pM, pN, pP);


        /* Shift the PSF so that the mid is at (0,0,0) */
        int64_t midM, midN, midP = -1;
        fim_argmax(Z, wM, wN, wP, &midM, &midN, &midP);
        //printf("max(PSF) = %f\n", fim_max(Z, wM*wN*wP));
        //printf("PSF(%ld, %ld, %ld) = %f\n", midM, midN, midP, Z[midM + wM*midN + wM*wN*midP]);
        fim_circshift(Z, wM, wN, wP, -midM, -midN, -midP);
        if(Z[0] != fim_max(Z, wM*wN*wP))
        {
            printf("Something went wrong here, the max of the PSF is in the wrong place\n");
            exit(1);
        }

        if(s->fulldump)
        {
            printf("Dumping to fullPSF.tif\n");
            fim_tiff_write_float(ftif, "fullPSF.tif", Z, NULL, wM, wN, wP);
        }

        dw_gettime(&prepared);
        /* In-place FFT may realloc, out-of-place FFT frees the input. */
        cK = fft_and_free(ff, dw_host_release(host->scratch), wM, wN, wP);
        dw_gettime(&transformed);
        if(s->method == DW_METHOD_SHBCUDA)
            fprintf(s->log,"PSF miss: plan %.6f prep %.6f FFT %.6f s\n",
                    timespec_diff(&planned,&checked), timespec_diff(&prepared,&planned),
                    timespec_diff(&transformed,&prepared));
    }
    if(s->method == DW_METHOD_SHBCUDA)
        fprintf(s->log,"PSF cache: %s lookup %.6f s\n",hit ? "hit" : "miss",
                timespec_diff(&checked,&begin));
    else
        fim_free(psf);
    if(s->verbosity > 0) { printf("Iterating "); fflush(stdout); }
    putdot(s);

    float * W = NULL;
    /* Sigma in Bertero's paper, introduced for Eq. 17 */
    // CUDA computes the same thresholded adjoint on device. Building it here
    // too would duplicate two FFTs and transfer a full padded weight volume.
    if(s->borderQuality > 0 && s->method != DW_METHOD_SHBCUDA)
    {
        fftwf_complex * F_one = initial_guess(ff, M, N, P, wM, wN, wP);
        here();
        float * P1 = fft_convolve_cc_conj_f2(ff, cK, F_one, wM, wN, wP);
        here();
        float sigma = 0.01; // Until 2021.11.25 used 0.001
#pragma omp parallel for shared(P1)
        for(size_t kk = 0; kk<wMNP; kk++)
        {
            if(P1[kk] > sigma)
            {
                P1[kk] = 1.0/P1[kk];
            } else {
                P1[kk] = 0;
            }
        }
        W = dw_host_take(host->weights,P1,wM,wN,wP);
        if(0){
        printf("\n\nTesting\n\n");
        for(size_t kk = 0; kk<wMNP; kk++)
        {
            P1[kk] = 0;
        }
        for(int mm = 0; mm<M; mm++)
        {
            for(int nn = 0; nn<N; nn++)
            {
                for(int pp = 0; pp<P; pp++)
                {
                    P1[mm + wM*nn + wM*wN*pp] = 1;
                }
            }
        }
        }
    }

    /*  x -- the initial guess
     *  xp -- the previous guess, initially set the same as x
     */

    float * x = NULL;
    float * xp = NULL;
    int device_flat = 0;
    float flat_value = 0.f;

    if(s->start_condition == DW_START_FLAT)
    {
        // Keep the original double-accumulation and float rounding. Only
        // the scalar, not a padded host volume, is needed to seed CUDA.
        flat_value = s->cuda_global_init ? s->cuda_flat_value : fim_sum(im, M*N*P)/wMNP;
#ifdef DW_CUDA
        // Extrapolation clamps the flat seed to the background on step 1.
        // Report both so an identical result can be distinguished from
        // a missed global-start override without changing the iterates.
        if(s->method==DW_METHOD_SHBCUDA && s->cuda_profile)
            fprintf(s->log,"PROFILE flat seed %.9g first_input %.9g\n",
                    flat_value,fmaxf(flat_value,params.background));
        device_flat = s->method == DW_METHOD_SHBCUDA &&
                      !getenv("DW_DISABLE_CUDA_INIT");
#endif
        if(!device_flat)
        {
            x = dw_host_take(host->current,fim_constant(wMNP,flat_value),wM,wN,wP);
        }
    }

    if(s->start_condition == DW_START_IDENTITY)
    {
        x = dw_host_alloc(host->current,wM,wN,wP);
        fim_insert(x, wM, wN, wP,
                   im, M, N, P);
    }

    if(s->start_condition == DW_START_LP)
    {
        x = dw_host_alloc(host->current,wM,wN,wP);
        float * im_lp = dw_host_take(host->scratch,fim_copy(im,input_count),M,N,P);
        fim_gsmooth(im_lp, M, N, P, 8);
        fim_insert(x, wM, wN, wP,
                   im_lp, M, N, P);
        dw_host_reset(host->scratch);
    }

    if(x) xp = dw_host_take(host->previous,fim_copy(x,wMNP),wM,wN,wP);

    if(!device_flat && (x == NULL || xp == NULL))
    {
        fprintf(stderr, "Internal error in %s %d\n", __FILE__, __LINE__);
        exit(EXIT_FAILURE);
    }



#ifdef DW_CUDA
    dw_gpu *gpu = NULL;
    dw_profile *profile = NULL;
    if(s->method == DW_METHOD_SHBCUDA)
    {
        if(s->cuda_profile) profile=gpu_profile_begin(s->log);
        gpu = gpu_start(M,N,P,execution.a,execution.b,execution.c,im,x,flat_value,
                        execution.weighted,cK,key,hit,&s->cuda_plans,s->log,profile,execution.layout);
        // Diagnostics read back the current estimate during iteration.
        // Normal CUDA output needs no padded host buffer.
        if(device_flat && (s->iterdump > 0 || s->tsv))
            x = dw_host_alloc(host->current,wM,wN,wP);
        // The global tile kernel survives until all tiles have finished.
        if(psf!=s->cuda_tile_psf) fim_free(psf);
        if(cK) fim_free(cK);
        cK = NULL;
    }
#endif
    while(dw_iterator_next(it) >= 0)
    {
        here();
        if(s->iterdump > 0){
            if(it->iter % s->iterdump == 0)
            {
#ifdef DW_CUDA
                if(gpu) gpu_read(gpu,x,0);
#endif
                float * temp = dw_host_take(host->scratch,
                    fim_subregion(x,wM,wN,wP,M,N,P),M,N,P);
                if(s->offset > 0)
                {
                    fim_add_scalar(temp, M*N*P, -s->offset);
                    fim_project_positive(im, M*N*P);
                }
                char * outname = gen_iterdump_name(s, it->iter);
                //printf(" Writing current guess to %s\n", outname);
                if(s->outFormat == 32)
                {
                    fim_tiff_write_float(ftif, outname, temp, NULL, M, N, P);
                } else {
                    fim_tiff_write(ftif, outname, temp, NULL, M, N, P);
                }
                free(outname);
                dw_host_reset(host->scratch);
            }
        }

        float * p = xp; /* Borrow the previous image for extrapolation. */

        /* Eq. 10 in SHB paper */
        double alpha = dw_shb_alpha(host->state);
#ifdef DW_CUDA
        if(gpu)
        {
            double err = gpu_step(gpu,alpha,params.background,params.positive,
                                  params.metric == DW_METRIC_IDIV,profile);
            dw_shb_advance(host,NULL,NULL);
            dw_iterator_set_error(it,err);
            dw_iterator_show(it,s);
            if(s->tsv)
            {
                gpu_read(gpu,x,0);
                benchmark_write(s,it->iter,it->error,x,M,N,P,wM,wN,wP);
            }
            continue;
        }
#endif


#pragma omp parallel for shared(p, x, xp)
            /* To be interpreted as p^k in Eq. 7 of SHB */
            for(size_t kk = 0; kk<wMNP; kk++)
            {
                p[kk] = x[kk] + alpha*(x[kk]-xp[kk]);
                if(p[kk]<params.background) p[kk]=params.background;
            }


        putdot(s);

        float *next = NULL;
        double err = iter_shb(ff,
            &next,
            im,
            cK, // FFT of PSF
            p, // Current guess
            //p,
            W, // Weights (to handle boundaries)
            wM, wN, wP, // Expanded size
            M, N, P, // Original size
            s,params.metric);
        /* Take the FFT result only after iter_shb has finished reading p. */
        dw_host_take(host->previous,next,wM,wN,wP);
        dw_shb_advance(host,&x,&xp);
        dw_iterator_set_error(it, err);
        /* Enforce a priori information about the lowest possible value */
        if(params.positive)
        {
#pragma omp parallel for shared(x)
            for(size_t kk = 0; kk<wMNP; kk++)
            {
                if(x[kk] < params.background)
                {
                    x[kk] = params.background;
                }
            }
        }
        here();
        putdot(s);
        dw_iterator_show(it, s);
        benchmark_write(s, it->iter, it->error, x, M, N, P, wM, wN, wP);

    } /* End of main loop */
    float *out = NULL;
#ifdef DW_CUDA
    if(gpu)
    {
        gpu_profile_mark(profile,"iterations");
        /* Upstream saves the previous iterate. Only --cuda-latest selects
           the just-completed update; the CPU comparison must use N+1. */
        // Preserve full diagnostic volumes and a control path for comparing
        // the old CPU crop. Otherwise download only the unpadded tile.
        if(s->cuda_assembly)
        {
            // The caller consumes the selected GPU iterate before the next
            // tile can recycle the workspace. No intermediate host tile.
            fprintf(s->log,"CUDA final readback: resident tile\n");
        }
        else if(s->fulldump || getenv("DW_DISABLE_CUDA_CROP"))
        {
            if(!x) x = dw_host_alloc(host->current,wM,wN,wP);
            gpu_read(gpu,x,!s->cuda_latest);
            fprintf(s->log,"CUDA final readback: padded %zu bytes\n",wMNP*sizeof(float));
        }
        else
        {
            size_t bytes = input_count*sizeof(float);
            out = dw_host_alloc(host->scratch,M,N,P);
            gpu_read_cropped(gpu,out,!s->cuda_latest);
            fprintf(s->log,"CUDA final readback: cropped %zu bytes\n",bytes);
        }
        gpu_profile_end(profile,!s->cuda_assembly);
        /* The run owns this workspace until a shape change or final cleanup. */
    }
#endif
    // Only the CPU path swaps host iterates. CUDA selected the result above.
    if(s->method != DW_METHOD_SHBCUDA && (!s->auto_gpu || !s->cuda_latest))
    {
        dw_shb_previous(host,&x,&xp);
    }

    /* Drop large unused images before allocating the final crop. */
    dw_host_reset(host->previous);

    if(s->verbosity > 0) {
        printf("\n");
    }

    dw_host_reset(host->weights);
    if(cK) fim_free(cK);

    if(s->fulldump)
    {
        printf("Dumping to fulldump.tif\n");
        fim_tiff_write(ftif, "fulldump.tif", x, NULL, wM, wN, wP);
    }

    if(!out && !s->cuda_assembly)
        dw_host_take(host->scratch,fim_subregion(x,wM,wN,wP,M,N,P),M,N,P);

    if(ff) dw_fft_destroy(ff);
    ff = NULL;
    fim_tiff_destroy(ftif);
    /* Return the FIM allocation to C, or NULL for a GPU-resident tile. */
    return dw_host_release(host->scratch);
}
