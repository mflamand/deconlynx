#include "method_shb_cl.h"
#include "opencl_iteration.h"

#define use_inplace_clfft 0

/* TODO:
 * FIX so that it works with use_inplace_clfft, probably an issue with cl_new
 * */

// #define here(x) printf("%s %s %d\n", __FILE__, __FUNCTION__, __LINE__);
#define here(x) ;

fimcl_t  * initial_guess_cl(clu_env_t * clu,
                            const int64_t M, const int64_t N, const int64_t P,
                            const int64_t wM, const int64_t wN, const int64_t wP)
{
    /* Create initial guess: the fft of an image that is 1 in MNP and 0 outside
     * M, N, P is the dimension of the microscopic image
     *
     * Possibly more stable to use the mean of the input image rather than 1
     */

    assert(wM >= M); assert(wN >= N); assert(wP >= P);

    float * one = fim_zeros(wM*wN*wP);

#pragma omp parallel for shared(one)
    for(int64_t cc = 0; cc < P; cc++) {
        for(int64_t bb = 0; bb < N; bb++) {
            for(int64_t aa = 0; aa < M; aa++) {
                one[aa + wM*bb + wM*wN*cc] = 1;
            }
        }
    }

    fimcl_t * gOne = fimcl_new(clu, fimcl_real, one, wM, wN, wP);
    here();
    fimcl_sync(gOne);
    here();
    fim_free(one);
    fimcl_t * gfOne = fimcl_fft(gOne);
    fimcl_free(gOne); // The out-of-place transform borrows its input.

    return gfOne;
}


static float hybrid_step(void *opaque,double alpha)
{
    OpenClJob *j=opaque;
    dw_opts *s=j->s;
    const size_t count=dw_host_count(j->a,j->b,j->c);
    float *x=j->x,*p=j->xp;
#pragma omp parallel for shared(x,p)
    for(size_t i=0;i<count;i++) {
        p[i]=x[i]+alpha*(x[i]-p[i]);
        if(p[i]<s->bg) p[i]=s->bg;
    }
    if(s->psigma>0) fim_gsmooth(x,j->a,j->b,j->c,s->psigma);
    putdot(s);
    float *next=NULL;
    float error=iter_shb_cl(j->clu,&next,j->im,j->psf,p,j->weights,
                            j->a,j->b,j->c,j->m,j->n,j->p,s);
    fim_free(p);
    j->xp=x;
    j->x=next;
    if(s->positivity) dw_shb_project(next,count,s->bg);
    putdot(s);
    return error;
}

float * deconvolve_shb_cl(float * restrict im,
                          const int64_t M, const int64_t N, const int64_t P,
                          float * restrict psf,
                          const int64_t pM, const int64_t pN, const int64_t pP,
                          dw_opts * s)
{

    if(s->verbosity > 3)
    {
        printf("deconv_w debug info:\n");
        printf("Will deconvolve an image of size %" PRId64 "x%" PRId64 "x%" PRId64 "\n", M, N, P);
        printf("Using a PSF of size %" PRId64 "x%" PRId64 "x%" PRId64 "\n", pM, pN, pP);
        printf("Output will be of size %" PRId64 "x%" PRId64 "x%" PRId64 "\n", M, N, P);
        printf("psf will be freed\n");
    }

    ftif_t * ftif = fim_tiff_new(s->log, s->verbosity);

    if(s->verbosity > 0)
    {
        #if use_inplace_clfft
        printf("Deconvolving (using inplace)\n");
        #else
        printf("Deconvolving\n");
        #endif
    }

    if(s->nIter == 0)
    {
        fim_tiff_destroy(ftif);
        fim_free(psf);
        return fim_copy(im, M*N*P);
    }


    if(s->bg_auto)
    {
        s->bg = fim_min(im, M*N*P);
        s->bg < 1 ? s->bg = 1 : 0;
        if(s->verbosity > 1)
        {
            printf("Setting the background level to %f\n", s->bg);
        }
    }

    if(fim_maxAtOrigo(psf, pM, pN, pP) == 0)
    {
        if(s->verbosity > 0)
        {
            printf(" ! SHBCL: PSF is not centered!\n");
        }
        if(s->log != stdout)
        {
            fprintf(s->log, " ! SHBCL: PSF is not centered!\n");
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

    if(wP %2 == 1)
    {
        /*  The jobb size is not divisable by 2.
         * potentially it could be faster to extend the job by
         * one slice in Z, but for some sizes, e.g. 85->86 it gets slower
         * some benchmarking or prediction should guide this, not just a flag.
         */
        if(s->experimental1)
        {
            printf("      Adding one extra slice to the job for performance"
                   " this is still experimental. \n");
            // One slice of the "job" should be cleared every iterations.
            wP++;
        }
    }

    wM = clu_next_fft_size(wM);
    wN = clu_next_fft_size(wN);
    wP = clu_next_fft_size(wP);
    // The compiled FFT must use the expanded grid, not the input dimensions.
    clu_env_t *clu=clu_acquire(&s->cl_plan,s->verbosity,s->cl_device,s->log,
                               M,N,P,wM,wN,wP);
    if(!clu) {
        fprintf(stderr,"OpenCL FFT allocation failed; try smaller tiles.\n");
        exit(EXIT_FAILURE);
    }

    /* Total number of pixels */
    size_t wMNP = wM*wN*wP;

    if(s->verbosity > 0)
    { printf("image: [%" PRId64 "x%" PRId64 "x%" PRId64 "], psf: [%" PRId64 "x%" PRId64 "x%" PRId64 "], job: [%" PRId64 "x%" PRId64 "x%" PRId64 "]\n",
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

    if(s->verbosity > 0)
    {
        printf("Iterating "); fflush(stdout);
    }

    // cK : "full size" fft of the PSF
    float * Z = fim_malloc(wMNP*sizeof(float));
    memset(Z, 0, wMNP*sizeof(float));
    /* Insert the psf into the bigger Z */
    fim_insert(Z, wM, wN, wP,
               psf, pM, pN, pP);

    fim_free(psf);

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

    //fftwf_complex * fftPSF = fft(Z, wM, wN, wP);
    fimcl_t * _clfftPSF = fimcl_new(clu, fimcl_real,
                                    Z, wM, wN, wP);
    // fimcl_fft_inplace(clfftPSF);
    fimcl_t * clfftPSF = fimcl_fft(_clfftPSF);
    fimcl_free(_clfftPSF);

    fim_free(Z);

    putdot(s);

    float * W = NULL;
    /* Sigma in Bertero's paper, introduced for Eq. 17 */
    if(s->borderQuality > 0)
    {
        //fftwf_complex * F_one = initial_guess(M, N, P, wM, wN, wP);
        here();
        fimcl_t * clfftOne = initial_guess_cl(clu, M, N, P, wM, wN, wP);
        here();
        //float * P1 = fft_convolve_cc_conj_f2(fftPSF, F_one, wM, wN, wP);
        fimcl_t * gclP1 = fimcl_convolve_conj(clfftOne, clfftPSF, CLU_KEEP_2ND);
        here();
        clfftOne = NULL; // freed already
        here();
        float * clP1 = fimcl_download(gclP1);
        fimcl_free(gclP1);
        here();
        //fim_tiff_write_float("P1.tif", P1, NULL, wM, wN, wP);
        //fim_tiff_write_float("P2.tif", clP1, NULL, wM, wN, wP);


        float sigma = 0.01;
#pragma omp parallel for shared(clP1)
        for(size_t kk = 0; kk<wMNP; kk++)
        {
            if(clP1[kk] > sigma)
            {
                clP1[kk] = 1/clP1[kk];
            } else {
                clP1[kk] = 0;
            }
        }
        W = clP1;
    }

    float sumg = fim_sum(im, M*N*P);

    /* x is the initial guess, initially the previous iteration,
     *  xp is
     *  set to be the same */

    float * x = fim_constant(wMNP, sumg / (float) wMNP);


    float * xp = fim_copy(x, wMNP);

    OpenClJob job={.s=s,.ftif=ftif,.clu=clu,.m=M,.n=N,.p=P,.a=wM,.b=wN,.c=wP,
                   .psf=clfftPSF,.im=im,.weights=W,.x=x,.xp=xp};
    cl_iterate(&job,hybrid_step);
    // Explicit hybrid SHB historically returns the previous estimate.
    x=job.xp;
    xp=job.x;

    if(xp != NULL)
    {
        fim_free(xp);
    }

    if(s->verbosity > 0) {
        printf("\n");
    }

    if(W != NULL)
    {
        fim_free(W); /* Allocated as P1 */
    }

    fimcl_free(clfftPSF);

    if(s->fulldump)
    {
        printf("Dumping to fulldump.tif\n");
        fim_tiff_write(ftif, "fulldump.tif", x, NULL, wM, wN, wP);
    }

    float * out = fim_subregion(x, wM, wN, wP, M, N, P);

    if(x != NULL)
    {
        fim_free(x);
    }

    // The run retains the environment, not the tile's images.
    fim_tiff_destroy(ftif);
    ftif=NULL;
    return out;
}


float iter_shb_cl(clu_env_t * clu,
                  float ** xp, // Output, f_(t+1)
                  const float * restrict im, // Input image
                  fimcl_t * restrict cK, // fft(psf)
                  float * restrict pk, // p_k, estimation of the gradient
                  float * restrict W, // Bertero Weights
                  const int64_t wM, const int64_t wN, const int64_t wP, // expanded size
                  const int64_t M, const int64_t N, const int64_t P, // input image size
                  __attribute__((unused)) const dw_opts * s)
{
    // We could reduce memory even further by using
    // the allocation for xp
    const size_t wMNP = wM*wN*wP;


#if use_inplace_clfft
    here();
    clu->verbose = 10;
    fimcl_t * _Pk = fimcl_new(clu, fimcl_real_inplace, pk, wM, wN, wP);
#else
    here();
    fimcl_t * _Pk = fimcl_new(clu, fimcl_real, pk, wM, wN, wP);
#endif

    here();
    clFinish(_Pk->clu->command_queue);
    here();

#if use_inplace_clfft
    fimcl_fft_inplace(_Pk);
    fimcl_t * Pk = _Pk;
#else
    fimcl_t * Pk = fimcl_fft(_Pk);
    fimcl_free(_Pk);
#endif

    here();

    here();
    clFinish(Pk->clu->command_queue);
    here();
    putdot(s);
    fimcl_t * gy = fimcl_convolve(Pk, cK, CLU_KEEP_2ND);
    here();
    float * y = fimcl_download(gy);
    here();
    fimcl_free(gy);
    here();

    /* consumes something like 9% of the total lift over to GPU! */
    float error = getError(y, im, M, N, P, wM, wN, wP, s->metric);

    putdot(s);

    /* fimcl_t * im = fimcl_new(clu, ...) // outside of the loop
     * fimcl_div(y, im, y); // y = im/y
     */

    const double mindiv = 1e-6; /* Smallest allowed divisor */
#pragma omp parallel for shared(y, im)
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

    #if use_inplace_clfft
    fimcl_t * _Y = fimcl_new(clu, fimcl_real_inplace, y, wM, wN, wP);
    #else
    fimcl_t * _Y = fimcl_new(clu, fimcl_real, y, wM, wN, wP);
    #endif

    clFinish(_Y->clu->command_queue);
    // fimcl_fft_inplace(Y);
    fimcl_t * Y = fimcl_fft(_Y);
    fimcl_free(_Y);

    clFinish(Y->clu->command_queue);
    fim_free(y);
    fimcl_t * gx = fimcl_convolve_conj(Y, cK, CLU_KEEP_2ND); // TODO
    here();
    float * x = fimcl_download(gx);
    fimcl_free(gx);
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

    xp[0] = x;
    return error;
}
