/*    Copyright (C) 2020 Erik L. G. Wernersson
 *
 *    This program is free software: you can redistribute it and/or modify
 *    it under the terms of the GNU General Public License as published by
 *    the Free Software Foundation, either version 3 of the License, or
 *    (at your option) any later version.
 *
 *    This program is distributed in the hope that it will be useful,
 *    but WITHOUT ANY WARRANTY; without even the implied warranty of
 *    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *    GNU General Public License for more details.
 *
 *    You should have received a copy of the GNU General Public License
 *    along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */



#include "dw.h"
#include "dw_util.h"
#include "dw_maxproj.h"
#include "dw_tiff_merge.h"
#include "dw_imshift.h"
#include "dw_version.h"
#ifndef WINDOWS
#include "dw_nuclei.h"
#endif
#include "dw_background.h"

/* Uncomment to include, requires linking with libpng and libz
 * can be build separately by the makefile in the src folder
 */
// #include "dw_otsu.h"
#ifndef WINDOWS
#include "dw_dots.h"
#include "dw_psf.h"
#include "dw_psf_sted.h"
#include "dw_align_dots.h"
#endif

#include "fim.h"
#include "fim_tiff.h"
#include "fft.h"
#include "tiling.h"
#ifdef DW_CUDA
#include "shb_cuda.h"
#endif
#include "sparse_preprocess_cli.h"

typedef int64_t i64;
typedef float f32;

/* Additive Vector Extrapolation (AVE) */
float * deconvolve_ave(float * restrict im, const int64_t M, const int64_t N, const int64_t P,
                       float * restrict psf, const int64_t pM, const int64_t pN, const int64_t pP,
                       dw_opts * s);


/* Determine Biggs' acceleration parameter alpha  */
float biggs_alpha(const float * restrict g,
                  const float * restrict gm,
                  const size_t wMNP, int mode);


/* Autocrop the PSF by:
 * 1/ Cropping if the size is larger than needed by the image.
 * 2/ Optionally, trim the sides in x and y where the PSF vanishes.
 */
float * psf_autocrop(float * psf, int64_t * pM, int64_t * pN, int64_t * pP,  // psf and size
                     int64_t M, int64_t N, int64_t P, // image size
                     dw_opts * s);

#ifdef OPENCL
#include "method_shb_cl.h"
#include "method_shb_cl2.h"
#endif

#include "method_identity.h"
#include "backend.h"
#include "method_rl.h"
#include "method_shb.h"

/* fftw3 wisdom data is stored and loaded from
 * $home/.config/
 *
 * Internally column major indexing is used, i.e., the distance
 * between elements is 1 for the first dimension and increases with
 * each new dimension.
 */


typedef uint16_t u16;
typedef uint32_t u32;
typedef float f32;

/* GLOBALS */
/* used by tiffErrHandler */
FILE * logfile = NULL;
/* END GLOBALS */


/* Determine the scaling so that the whole range of uint16_t values
 * are used. n is the number of pixels. */
static float scaling_for_u16(const float * V, size_t n)
{
    return ( pow(2, 16) - 1.0 ) / fim_max(V, n);
}


static int raw_to_npio(const char * outfile,
                       const char * infile, // Always f32 raw
                       u32 M, u32 N, u32 P,
                       int outformat, float scaling)
{
    npio_dtype format = NPIO_U16;
    if(outformat == 32)
    {
        format = NPIO_F32;
    }
    int shape[3] = {P, N, M};
    if(npio_write(outfile, 3, shape,
                  NULL, // DATA
                  format, format) == 0)
    {
        fprintf(stderr, "Unable to write to %s\n", outfile);
        return 1;
    }
    // Get the start position
    npio_t * meta = npio_load_metadata(outfile);
    if(meta == NULL)
    {
        fprintf(stderr, "Unable to read from %s\n", outfile);
        return 1;
    }
    size_t startpos = meta->data_offset;
    npio_free(meta);

    /* No scaling is used with f32 */
    if(format == NPIO_F32)
    {
        FILE * fout = fopen(outfile, "a+b");
        dw_fseek(fout, startpos, SEEK_SET);
        if(fout == NULL)
        {
            printf("Unable to open %s for appending\n", outfile);
            return 1;
        }
        FILE * fin = fopen(infile, "rb");
        if(fin == NULL)
        {
            printf("Unable to open %s for reading\n", infile);
            fclose(fout);
            return 1;
        }
        size_t buff_elements = 262144;
        float * buf = calloc(buff_elements, sizeof(float));
        size_t nel_read = 0;
        size_t nel_total = 0;
        while((nel_read = fread(buf, sizeof(float), buff_elements, fin)) > 0)
        {
            fwrite(buf, sizeof(float), nel_read, fout);
            nel_total += nel_read;
        }
        fclose(fin);
        fclose(fout);
        free(buf);
        printf("Wrote %zu elements (%zu bytes)\n",
               nel_total, nel_total*sizeof(float));
        return 0;
    }

    /* No scaling is used with f32 */
    if(format == NPIO_U16)
    {
        FILE * fout = fopen(outfile, "a+b");
        if(fout == NULL)
        {
            printf("Unable to open %s for appending\n", outfile);
            return 1;
        }
        dw_fseek(fout, startpos, SEEK_SET);

        FILE * fin = fopen(infile, "rb");
        if(fin == NULL)
        {
            printf("Unable to open %s for reading\n", infile);
            fclose(fout);
            return 1;
        }
        size_t buff_elements = 262144;
        f32 * rbuf = calloc(buff_elements, sizeof(f32));
        assert(rbuf != NULL);
        u16 * wbuf = calloc(buff_elements, sizeof(u16));
        size_t nel_read = 0;
        size_t nel_total = 0;
        while((nel_read = fread(rbuf, sizeof(f32), buff_elements, fin)) > 0)
        {
            for(size_t kk = 0; kk < nel_read; kk++)
            {
                wbuf[kk] = nearbyintf((float) rbuf[kk] * scaling);
            }

            size_t nwritten = fwrite(wbuf, sizeof(u16), nel_read, fout);
            if(nwritten != nel_read)
            {
                fprintf(stderr, "Error while writing to %s\n", outfile);
                exit(EXIT_FAILURE);
            }
            nel_total += nel_read;
        }
        fclose(fin);
        fclose(fout);
        free(rbuf);
        free(wbuf);
        printf("Wrote %zu elements (%zu bytes)\n",
               nel_total, nel_total*sizeof(float));
        return 0;
    }

    return 1;
}

dw_iterator_t * dw_iterator_new(const dw_opts * s)
{
    dw_iterator_t * it = calloc(1, sizeof(dw_iterator_t));
    assert(it != NULL);
    it->error = 1;
    it->lasterror = 1;
    it->itertype = s->iter_type;
    it->abserror = s->err_abs;
    it->relerror = s->err_rel;
    it->iter = -1;
    it->niter = s->nIter;
    if(it->itertype != DW_ITER_FIXED)
    {
        it->niter = s->maxiter;
    }

    return it;
}

int dw_iterator_next(dw_iterator_t * it)
{
    it->iter++;
    switch(it->itertype)
    {
    case DW_ITER_FIXED:
        //printf("DW_ITER_FIXED\n");
        break;
    case DW_ITER_REL:
        //printf("DW_ITER_REL, %e, %e\n", fabs(it->error - it->lasterror)/it->error, it->relerror);
        if(it->iter < 2)
        {
            it->lasterror = 2*it->error*it->relerror;
        }
        if(fabs(it->error - it->lasterror)/it->error < it->relerror)
        {
            return -1;
        }
        break;
    case DW_ITER_ABS:
        //printf("DW_ITER_ABS %f < %f ?\n", it->error, it->abserror);
        if(it->iter > 0 && it->error < it->abserror)
        {
            return -1;
        }
        break;
    }

    if(it->iter >= it->niter)
    {
        return -1;
    }

    return it->iter;
}

void dw_iterator_set_error(dw_iterator_t * it, float err)
{
    it->lasterror = it->error;
    it->error = err;
}

void dw_iterator_show(dw_iterator_t * it, const dw_opts *s)
{
    if(s->verbosity > 0){
        printf("\r                                             ");
        if(s->metric == DW_METRIC_MSE)
        {
            printf("\rIteration %3d/%3d, fMSE=%.3e ",
                   it->iter+1, it->niter, it->error);
        }
        if(s->metric == DW_METRIC_IDIV)
        {
            printf("\rIteration %3d/%3d, Idiv=%.3e ",
                   it->iter+1, it->niter, it->error);
        }
        if(it->itertype == DW_ITER_REL && it->iter > 1)
        {
            double rel = fabs(it->error - it->lasterror)/it->error;
            printf("(%.3e", rel);
            if(rel > it->relerror)
            {
                printf(" > ");
            } else {
                printf(" < ");
            }
            printf("%.3e) ", it->relerror);
        }
        if(it->itertype == DW_ITER_ABS && it->iter > 0)
        {
            printf("(");
            if(it->error > it->abserror)
            {
                printf(" > ");
            } else {
                printf(" < ");
            }
            printf("%.3e) ", it->abserror);
        }
        fflush(stdout);
    }

    if(s->log != NULL && s->log != stdout)
    {
        if(s->metric == DW_METRIC_MSE)
        {
            fprintf(s->log, "Iteration %3d/%3d, fMSE=%e\n",
                    it->iter+1, it->niter, it->error);
        }
        if(s->metric == DW_METRIC_IDIV)
        {
            fprintf(s->log, "Iteration %3d/%3d, Idiv=%e\n",
                    it->iter+1, it->niter, it->error);
        }
        fflush(s->log);
    }
}
void dw_iterator_free(dw_iterator_t * it)
{
    free(it);
}

dw_opts * dw_opts_new(void)
{
    dw_opts * s = calloc(1, sizeof(dw_opts));
    assert(s != NULL);
    s->nThreads_FFT = dw_get_threads();
    s->nThreads_OMP = s->nThreads_FFT;

    s->nThreads_FFT < 1 ? s->nThreads_FFT = 1 : 0;
    s->nThreads_OMP < 1 ? s->nThreads_OMP = 1 : 0;

    s->fft_inplace = 1;

    s->nIter = 1; /* Always overwritten if used */
    s->maxiter = 250;
    s->err_rel = 0.02;
    s->err_abs = 1; /* Always overwritten if used */
    s->nIter_auto = 1;
    s->imFile = NULL;
    s->psfFile = NULL;
    s->outFile = NULL;
    s->logFile = NULL;
    s->refFile = NULL;
    s->tsvFile = NULL;
    s->iter_type = DW_ITER_REL;
    s->tsv = NULL;
    s->ref = NULL;
    s->prefix = malloc(10*sizeof(char));
    assert(s->prefix != NULL);
    sprintf(s->prefix, "dw");
    s->log = NULL;
    s->color = 1;
    s->verbosity = 1;
    s->showTime = 0;
    s->overwrite = 0;
    s->tiling_maxSize = -1;
    s->tiling_padding = 20;
    s->cuda_latest = 0;
    s->cuda_profile = 0;
    s->cuda_assembly = NULL;
    s->cuda_tile_count = 0;
    s->method = DW_METHOD_SHB;
    s->fun = deconvolve_shb;
    s->iterdump = 0;
    s->xycropfactor = 0.001;
    s->commandline = NULL;
    s->onetile = 0;
    s->borderQuality = 2;
    s->outFormat = 16; // write 16 bit int
    s->scaling = -1.0;
    s->experimental1 = 0;
    s->fulldump = 0;
    s->positivity = 1;
    s->bg = 1e-2; /* Should be strictly positive or pixels will be freezed */
    s->bg_auto = 1;
    /* A scalar offset/constant added to the image before processing
       and removed after processing. Believed to reduce the influence
       of Gaussian noise for low pixel values. */
    s->offset = 5;
    s->flatfieldFile = NULL;
    s->lookahead = 0;
    s->psigma = 0;
    s->biggs = 1;
    s->metric = DW_METRIC_IDIV;
    dw_gettime(&s->tstart);
    s->fftw3_planning = FFTW_MEASURE;
    s->alphamax = 1;

    /* https://no-color.org/ */
    char *no_color = getenv("NO_COLOR");
    if (no_color != NULL && no_color[0] != '\0')
    {
        s->color = 0;
    }

    s->start_condition = DW_START_FLAT;

    return s;
}

void dw_show_iter(dw_opts * s, int it, int nIter, float err)
{
    if(s->verbosity > 0){
        printf("\r                                             ");
        if(s->metric == DW_METRIC_MSE)
        {
            printf("\rIteration %3d/%3d, fMSE=%e ", it+1, nIter, err);
        }
        if(s->metric == DW_METRIC_IDIV)
        {
            printf("\rIteration %3d/%3d, Idiv=%e ", it+1, nIter, err);
        }
        fflush(stdout);
    }

    if(s->log != NULL && s->log != stdout)
    {
        if(s->metric == DW_METRIC_MSE)
        {
            fprintf(s->log, "Iteration %3d/%3d, fMSE=%e\n", it+1, nIter, err);
        }
        if(s->metric == DW_METRIC_IDIV)
        {
            fprintf(s->log, "Iteration %3d/%3d, Idiv=%e\n", it+1, nIter, err);
        }
        fflush(s->log);
    }
}


char * gen_iterdump_name(
    __attribute__((unused)) const dw_opts * s,
    int it)
{
    // Generate a name for the an iterdump file
    // at iteration it
    char * name = malloc(strlen(s->outFolder) + 100*sizeof(char));
    assert(name != NULL);
    sprintf(name, "%sitd%05d.tif", s->outFolder, it);
    return name;
}

int64_t int64_t_max(int64_t a, int64_t b)
{
    if( a > b)
        return a;
    return b;
}

void dw_opts_free(dw_opts ** sp)
{
    dw_opts * s = sp[0];
#ifdef OPENCL
    clu_clear(&s->cl_plan);
#endif
#ifdef DW_CUDA
    /* An interrupted tiled run must not flush a partial accumulator. */
    gpu_assembly_discard(&s->cuda_assembly);
    gpu_release_plans(&s->cuda_plans);
    gpu_free_choices(&s->cuda_choices);
#endif
    free(s->imFile);
    free(s->psfFile);
    free(s->outFile);
    free(s->outFolder);
    free(s->logFile);
    free(s->flatfieldFile);
    free(s->prefix);
    free(s->commandline);
    free(s->ref);
    free(s->refFile);
    free(s->tsvFile);
    if(s->tsv != NULL)
    {
        fclose(s->tsv);
    }
    free(s->tempFolder);
    free(s);
}

void dw_opts_fprint(FILE *f, dw_opts * s)
{
    f == NULL ? f = stdout : 0;

    fprintf(f, "> Settings:\n");
    fprintf(f, "image:  %s\n", s->imFile);
    if(s->flatfieldFile != NULL)
    {
        fprintf(f, "flat field: %s\n", s->flatfieldFile);
    }
    fprintf(f, "psf:    %s\n", s->psfFile);
    fprintf(f, "output: %s\n", s->outFile);
    fprintf(f, "log file: %s\n", s->logFile);
    fprintf(f, "nIter:  %d\n", s->nIter);
    fprintf(f, "nThreads for FFT: %d\n", s->nThreads_FFT);
    fprintf(f, "nThreads for OMP: %d\n", s->nThreads_OMP);
    fprintf(f, "verbosity: %d\n", s->verbosity);
    if(s->bg_auto == 1)
    {
        fprintf(f, "background level: auto\n");
    } else {
        fprintf(f, "background level: %f\n", s->bg);
    }

    switch(s->method)
    {
    case DW_METHOD_RL:
        fprintf(f, "method: Richardson-Lucy (RL)\n");
        break;
    case DW_METHOD_ID:
        fprintf(f, "method: Identity, doing nothing (ID)\n");
        break;
    case DW_METHOD_SHB:
        fprintf(f, "method: Scaled Heavy Ball (SHB)\n");
        break;
    case DW_METHOD_SHBCUDA:
        fprintf(f, "method: Scaled Heavy Ball + CUDA (cuFFT)\n");
        break;
#ifdef OPENCL
    case DW_METHOD_SHBCL:
        fprintf(f, "method: Scaled Heavy Ball + OpenCL for FFT (SHBCL)\n");
        break;
    case DW_METHOD_SHBCL2:
        fprintf(f, "method: Scaled Heavy Ball + OpenCL (SHBCL2)\n");
        break;
#endif
    }
    switch(s->metric)
    {
    case DW_METRIC_MSE:
        fprintf(f, "metric: MSE\n");
        break;
    case DW_METRIC_IDIV:
        fprintf(f, "metric: Idiv\n");
        break;
    }
    switch(s->iter_type)
    {
    case DW_ITER_ABS:
        fprintf(f, "Stopping on absolute error: %e or %d iterations\n",
                s->err_abs, s->maxiter);
        break;
    case DW_ITER_REL:
        fprintf(f, "Stopping on relative error: %e or %d iterations\n",
                s->err_rel, s->maxiter);
        break;
    case DW_ITER_FIXED:
        fprintf(f, "Stopping after %d iterations\n",
                s->nIter);
        break;
    }
    if(s->psigma > 0)
    {
        fprintf(f, "pre-filtering enabled, sigma = %f\n", s->psigma);
    }
    if(s->overwrite == 1)
    { fprintf(f, "overwrite: YES\n"); } else
    { fprintf(f, "overwrite: NO\n"); }

    if(s->tiling_maxSize > 0)
    {
        fprintf(f, "tiling, maxSize: %d\n", s->tiling_maxSize);
        fprintf(f, "tiling, padding: %d\n", s->tiling_padding);
    } else {
#ifdef DW_CUDA
        if(s->method == DW_METHOD_SHBCUDA && s->tiling_maxSize < 0)
            fprintf(f, "tiling: automatic CUDA memory check\n");
        else
#endif
            fprintf(f, "tiling: OFF\n");
    }
    fprintf(f, "XY crop factor: %f\n", s->xycropfactor);
    fprintf(f, "Offset: %f\n", s->offset);
    fprintf(f, "Output Format: ");
    switch(s->outFormat){
    case 16:
        fprintf(f, "16 bit integer\n");
        break;
    case 32:
        fprintf(f, "32 bit float\n");
        break;
    default:
        fprintf(f, "ERROR: Unknown\n");
        break;
    }
    if(s->outFormat == 16)
    {
        if(s->scaling <= 0)
        {
            fprintf(f, "Scaling: Automatic\n");
        } else {
            fprintf(f, "Scaling value: %f\n", s->scaling);
        }

    }

    fprintf(f, "Border Quality: ");
    switch(s->borderQuality){
    case 0:
        fprintf(f, "0 No boundary handling\n");
        break;
    case 1:
        fprintf(f, "1 Somewhere between 0 and 2\n");
        break;
    case 2:
        fprintf(f, "2 Minimal boundary artifacts\n");
        break;
    default:
        ;
    }
    fprintf(f, "FFT lookahead: %d", s->lookahead);

    if(s->onetile == 1)
    {
        fprintf(f, "DEBUG OPTION: ONETILE = TRUE (only first tile will be deconvolved)\n");
    }
    fprintf(f, "\n");

    fprintf(f, "FFTW3 plan: ");
    switch(s->fftw3_planning)
    {
    case FFTW_ESTIMATE:
        fprintf(f, "FFTW_ESTIMATE (--noplan)\n");
        break;
    case FFTW_MEASURE:
        fprintf(f, "FFTW_MEASURE\n");
        break;
    case FFTW_PATIENT:
        fprintf(f, "FFTW_PATIENT\n");
        break;
    case FFTW_EXHAUSTIVE:
        fprintf(f, "FFTW_EXHAUSTIVE\n");
        break;
    default:
        fprintf(f, "UNKNOWN/Wrongly Set\n");
        break;
    }

    fprintf(f, "Initial guess: ");
    switch(s->start_condition)
    {
    case DW_START_FLAT:
        fprintf(f, "Flat average\n");
        break;
    case DW_START_IDENTITY:
        fprintf(f, "Identity\n");
        break;
    case DW_START_LP:
        fprintf(f, "Low pass filtered\n");
    }
    return;
}



void fulldump(dw_opts * s, float * A, size_t M, size_t N, size_t P, char * name)
{
    /* Write A to disk as fulldump_<name>.tif if s->fulldump = 1 */
    if(s->fulldump != 1)
    {
        return;
    }
    assert(name != NULL);

    if(A != NULL)
    {
        printf("Dumping to %s\n", name);
        ftif_t * ftif = fim_tiff_new(stdout, s->verbosity);
        fim_tiff_write_float(ftif, name, A, NULL, M, N, P);
        fim_tiff_destroy(ftif);
    }
    return;
}

void dw_fprint_info(FILE * f, dw_opts * s)
{
    f == NULL ? f = stdout : 0;

    fprintf(f, "deconwolf: '%s'\n", deconwolf_version);

    if(f != stdout)
    {
#ifndef WINDOWS
        fprintf(f, "PID: %d\n",  (int) getpid());
#endif
    }

    if(f != stdout)
    {
        char cwd[1024];
        if (dw_getcwd(cwd, sizeof(cwd)) != NULL) {
            fprintf(f, "PWD: %s\n", cwd);
        }
    }

    if(f != stdout)
    {
        if(s->commandline != NULL)
        {
            fprintf(f, "CMD: %s\n", s->commandline);
        }
    }

#ifdef GIT_VERSION
    fprintf(f, "GIT_VERSION: '%s'\n", GIT_VERSION);
#endif

#ifdef CC_VERSION
    fprintf(f, "COMPILER: '%s'\n", CC_VERSION);
#endif

    fprintf(f, "BUILD_DATE: '%s'\n", __DATE__);
#ifdef CUDA
    fprintf(f, "FFT Backend: 'cuFFT\n");
#else
#ifndef WINDOWS
    fprintf(f, "FFT Backend: '%s'\n", fftwf_version);
#endif
#endif
    fprintf(f, "TIFF Backend: '%s'\n", TIFFGetVersion());

    if(f != stdout)
    {
#ifndef WINDOWS
        char * user = getenv("USER");
        if(user != NULL)
        { fprintf(f, "USER: '%s'\n", user); }
#endif

#ifndef WINDOWS
        char * hname = malloc(1024*sizeof(char));
        assert(hname != NULL);
        if(gethostname(hname, 1023) == 0)
        {
            fprintf(f, "HOSTNAME: '%s'\n", hname);
        }
        free(hname);
#endif
    }

#ifdef _OPENMP
    fprintf(f, "OpenMP: YES\n");
#endif

#ifdef OPENCL
    fprintf(f, "OpenCL: YES\n");
#else
    fprintf(f, "OpenCL: No. (Rebuild with OPENCL=1 to enable)\n");
#endif

#ifdef VKFFT
    fprintf(f, "VkFFT: YES\n");
#endif

#ifndef NDEBUG
    fprintf(f, "Warning: Built in debug mode (NDEBUG not defined)\n");
#endif

    if(s->verbosity > 1)
    {
        fprintf(f, "sizeof(int) = %zu\n", sizeof(int));
        fprintf(f, "sizeof(float) = %zu\n", sizeof(float));
        fprintf(f, "sizeof(double) = %zu\n", sizeof(double));
        fprintf(f, "sizeof(size_t) = %zu\n", sizeof(size_t));
    }

    fprintf(f, "\n");
    fflush(f);
    return;
}

static void
getCmdLine(int argc, char ** argv, dw_opts * s)
{
    // Copy the command line to s->commandline
    size_t lcmd = 2;
    for(int kk = 0; kk<argc; kk++)
    {
        lcmd += strlen(argv[kk]) + 4;
    }

    s->commandline = calloc(lcmd, 1);
    assert(s->commandline != NULL);
    snprintf(s->commandline, lcmd, "%s", "");

    for(int kk = 0; kk<argc; kk++)
    {
        size_t pos = strlen(s->commandline);
        snprintf(s->commandline+pos, lcmd, "'%s' ", argv[kk]);
    }

    return;
}

dw_init_status dw_opts_validate_and_init(dw_opts * s)
{

    if(s->offset < 0)
    {
        printf("WARNING: A negative offset not allowed, setting it to 0\n");
        s->offset = 0;
    }

    if(s->zcrop < 0)
    {
        fprintf(stderr,
                "the zcrop value (--cz) can not be negative\n");
        return EXIT_FAILURE;
    }

    if(s->zcrop > 0)
    {
        if(s->auto_zcrop > 0)
        {
            fprintf(stderr, "zcrop and auto_zcrop can not be combined\n");
            return EXIT_FAILURE;
        }
        if(s->tiling_maxSize > 0)
        {
            fprintf(stderr, "zcrop can not be combined with tiling\n");
            return EXIT_FAILURE;
        }
    }

    if( (s->auto_zcrop > 0) && (s->tiling_maxSize > 0))
    {
        fprintf(stderr, "auto_zcrop can not be combined with tiling\n");
        return EXIT_FAILURE;
    }


    if(s->input_image == NULL)
    {
        if(s->imFile == NULL)
        {
            fprintf(stderr, "ERROR: No image file specified\n");
            return EXIT_FAILURE;
        }
    }

    if(s->input_psf == NULL)
    {
        if(s->psfFile == NULL)
        {
            fprintf(stderr, "ERROR: No PSF file specified\n");
            return EXIT_FAILURE;
        }
    }


    /* Set s->outFile and s->outFolder based on s->imFile */
    if(s->write_result_to_buffer == 0)
    {
        if(s->outFile == NULL)
        {
        s->outFile = dw_prefix_file(s->imFile, s->prefix);

        char * dname = dw_dirname(s->imFile);
        s->outFolder = malloc(strlen(dname) + 16);
        assert(s->outFolder != NULL);
        sprintf(s->outFolder, "%s%c", dname, FILESEP);
        free(dname);
        if(s->verbosity > 1)
        {
            printf("outFile: %s, outFolder: %s\n", s->outFile, s->outFolder);
        }
    } else {
        if( dw_isdir(s->outFile) )
        {
            if(s->verbosity > 0)
            {
                printf("--out describes a folder");
            }
            free(s->outFolder);
            s->outFolder = malloc(strlen(s->outFile) + 8);
            assert(s->outFolder != NULL);
            sprintf(s->outFolder, "%s%c", s->outFile, FILESEP);
            free(s->outFile);
            char * basename = dw_basename(s->imFile);
            char * outfile0 = malloc(strlen(basename) + strlen(s->outFolder) + 8);
            assert(outfile0 != NULL);
            sprintf(outfile0, "%s%c%s", s->outFolder, FILESEP, basename);
            s->outFile = dw_prefix_file(outfile0, s->prefix);
            free(outfile0);
        } else {
            char * dname = dw_dirname(s->outFile);
            free(s->outFolder);
            s->outFolder = malloc(strlen(dname) + 16);
            assert(s->outFolder != NULL);
            sprintf(s->outFolder, "%s%c", dname, FILESEP);
            free(dname);
        }
    }
    }

    if(s->write_result_to_buffer == 0)
    {
    if(! s->iterdump)
    {
        if( s->overwrite == 0 && dw_isfile(s->outFile))
        {
            printf("%s already exist. Use --overwrite to overwrite existing files.\n",
                   s->outFile);
            return EXIT_FAILURE;
        }
    }
    }

    if(s->nThreads_FFT < 1 || s->nThreads_OMP < 1)
    {
        printf("Invalid number of threads (%d), "
               "please verify your command line\n", s->nThreads_FFT);
        return EXIT_FAILURE;
    }

    if(s->log == NULL)
    {
    s->logFile = malloc(strlen(s->outFile) + 10);
    assert(s->logFile != NULL);
    sprintf(s->logFile, "%s.log.txt", s->outFile);
    }


    if(s->tsvFile != NULL)
    {
        s->tsv = fopen(s->tsvFile, "w");
        if(s->tsv == NULL)
        {
            fprintf(stderr, "Failed to open %s for writing\n", s->tsvFile);
            return EXIT_FAILURE;
        }
        fprintf(s->tsv, "iteration\ttime\tKL\n");
    }

    if(s->verbosity > 2)
    {
        printf("Command line arguments accepted\n");
    }

    if(s->tempFolder == NULL)
    {
        char * tmpdir = getenv("DW_TEMPDIR");
        if(tmpdir)
        {
            s->tempFolder = strdup(tmpdir);
        }
    }

    if(s->tempFolder != NULL)
    {
        if(!dw_isdir(s->tempFolder))
        {
            fprintf(stderr, "the temp folder '%s' does not exist\n", s->tempFolder);
            return EXIT_FAILURE;
            exit(1);
        }
    }
    return EXIT_SUCCESS;
}

int dw_opts_enable_gpu(dw_opts * s)
{
    if(s->method != DW_METHOD_SHB) return EXIT_SUCCESS;
    s->auto_gpu=1;
    // Resolve the backend before allocating image or FFT buffers. Never
    // restart an in-progress reconstruction after a processing error.
    DwCudaProbe cuda=NULL;
    DwClProbe opencl=NULL;
    BackendCapabilities caps;
#ifdef DW_CUDA
    if(!getenv("DW_DISABLE_CUDA")) cuda=gpu_probe;
#endif
#ifdef OPENCL
    if(!getenv("DW_DISABLE_OPENCL")) opencl=clu_probe;
#endif
    const DwBackend selected=dw_select_backend(&caps,
        s->cl_device_set?s->cl_device:-1,cuda,opencl);
    if(selected==DW_BACKEND_CUDA){
        s->method=DW_METHOD_SHBCUDA;
        s->fun=&deconvolve_shb;
        fprintf(stderr,"Auto backend: CUDA (shbcuda)\n");
        return EXIT_SUCCESS;
    }
#ifdef OPENCL
    if(selected==DW_BACKEND_OPENCL){
        s->cl_device=caps.opencl_index;
        s->method=DW_METHOD_SHBCL2;
        s->fun=&deconvolve_shb_cl2;
        fprintf(stderr,"Auto backend: OpenCL (shbcl2), device %d\n",s->cl_device);
        return EXIT_SUCCESS;
    }
#endif
    s->fun=&deconvolve_shb;
    fprintf(stderr,"Auto backend: CPU (shb); no usable GPU selected\n");
    return EXIT_SUCCESS;
}

void dw_argparsing(int argc, char ** argv, dw_opts * s)
{

    getCmdLine(argc, argv, s);

    struct option longopts[] = {
#ifdef DW_CUDA
        { "cuda-latest",no_argument, NULL, 1001 },
        { "cuda-profile",no_argument, NULL, 1003 },
        { "cuda-fft-auto",no_argument, NULL, 1002 },
#endif
        { "no-inplace",no_argument,       NULL, '1' },
        { "ompthreads",required_argument, NULL, '2' },
        { "psf-pass",  required_argument, NULL, '3' },
	{ "cldevice",  required_argument, NULL, '4' },
        { "start_flat",no_argument,       NULL, '5' },
        { "start_id",  no_argument,       NULL, '6' },
        { "start_lp",  no_argument,       NULL, '7' },
        { "temp",      required_argument, NULL, '9' },
        { "noplan",    no_argument,       NULL, 'a' },
        { "bg",        required_argument, NULL, 'b' },
        { "threads",   required_argument, NULL, 'c' },
        { "tsv",       required_argument, NULL, 'd' },
        { "abserror",  required_argument, NULL, 'e' },
        { "prefix",    required_argument, NULL, 'f' },
        { "times",     no_argument,       NULL, 'g' },
        { "help",      no_argument,       NULL, 'h' },
        { "iterdump",  no_argument,       NULL, 'i' },
        { "relerror",  required_argument, NULL, 'j' },
        { "verbose",   required_argument, NULL, 'l' },
        { "method",    required_argument, NULL, 'm' },
        { "iter",      required_argument, NULL, 'n' },
        { "out",       required_argument, NULL, 'o' },
        { "tilepad",   required_argument, NULL, 'p' },
        { "offset",    required_argument, NULL, 'q' },
        { "tilesize",  required_argument, NULL, 's' },
        { "test",      no_argument,       NULL, 't' },
        { "tempdir",   required_argument, NULL, 'u' },
        { "version",   no_argument,       NULL, 'v' },
        { "overwrite", no_argument,       NULL, 'w' },
        { "xyfactor",  required_argument, NULL, 'x' },
        { "az",        required_argument, NULL, 'A' },
        { "bq",        required_argument, NULL,  'B' },
        { "flatfield", required_argument, NULL,  'C' },
        { "fulldump",  no_argument,       NULL,  'D' },
        { "float",     no_argument,       NULL,  'F' },
        { "gpu",       no_argument,       NULL,  'G' },
        { "niterdump", required_argument, NULL,  'I' },
        { "lookahead", required_argument, NULL,  'L' },
        { "mse",       no_argument,       NULL,  'M' },
        { "maxiter",   required_argument, NULL,  'N' },
        { "periodic",  no_argument,       NULL,  'O' },
        { "ref",       required_argument, NULL,  'R' },
        { "scaling",   required_argument, NULL,  'S' },
        { "onetile",   no_argument,       NULL,  'T' },
        { "nopos",     no_argument,       NULL,  'P' },
        { "psigma",    required_argument, NULL,  'Q' },
        { "expe1",     no_argument,       NULL,  'X' },
        { "cz",        required_argument, NULL,  'Z' },
        { NULL,           0,                 NULL,   0   }
    };


    int known_method = 1;
    int ch;
    int prefix_set = 0;
    int auto_gpu = 0, explicit_method = 0;

    while((ch = getopt_long(argc, argv,
                            "12345679ab:c:f:Gghil:m:n:o:p:q:s:tu:vwx:A:B:C:DFI:L:MOR:S:TPQ:X:Z:",
                            longopts, NULL)) != -1)
    {
        switch(ch) {
        case 1001:
            s->cuda_latest=1;
            break;
        case 1003:
            s->cuda_profile=1;
            break;
        case 1002:
            s->cuda_fft_auto=1;
            break;
        case '1':
            s->fft_inplace = 0;
            break;
        case '2':
            s->nThreads_OMP = atoi(optarg);
            break;
        case '3':
            s->psf_pass = atof(optarg);
            break;
	case '4':
            {
                char *end;
                long dev=strtol(optarg,&end,10);
                if(end==optarg || *end || dev<0 || dev>INT32_MAX){
                    fprintf(stderr,"Invalid OpenCL device index: %s\n",optarg);
                    exit(EXIT_FAILURE);
                }
                s->cl_device=(int)dev;
                s->cl_device_set=1;
            }
            break;
        case '5':
            s->start_condition = DW_START_FLAT;
            break;
        case '6':
            s->start_condition = DW_START_IDENTITY;
            break;
        case '7':
            s->start_condition = DW_START_LP;
            break;
        case '9':
            s->alphamax = atof(optarg);
            break;
        case 'C':
            s->flatfieldFile = strdup(optarg);
            break;
        case 'a':
            s->fftw3_planning = FFTW_ESTIMATE;
            break;
        case 'A':
            s->auto_zcrop = atoi(optarg);
            break;
        case 'b':
            s->bg = atof(optarg);
            s->bg_auto = 0;
            break;
        case 'd': /* diagnostics */
            s->tsvFile = strdup(optarg);
            break;
        case 'e': /* --abserror */
            s->err_abs = atof(optarg);
            s->iter_type = DW_ITER_ABS;
            break;
        case 'g':
            s->showTime = 1;
            break;
        case 'G':
            auto_gpu=1;
            break;
        case 'j': /* --relerror */
            s->err_rel = atof(optarg);
            s->iter_type = DW_ITER_REL;
            break;
        case 'L':
            s->lookahead = atoi(optarg);
            break;
        case 'M':
            s->metric = DW_METRIC_MSE;
            break;
        case 'N':
            s->maxiter = atoi(optarg);
            break;
        case 'O':
            s->borderQuality = 0;
            break;
        case 'P':
            s->positivity = 0;
            printf("Turning off positivity constraint!\n");
            break;
        case 'q':
            s->offset = atof(optarg);
            break;
        case 'Q':
            s->psigma = atof(optarg);
            break;
        case 'D':
            s->fulldump = 1;
            break;
        case 'F':
            s->outFormat = 32;
            break;
        case 'B':
            s->borderQuality = atoi(optarg);
            break;
        case 'v':
            dw_fprint_info(NULL, s);
            exit(0);
            break;
        case 'h':
            dw_usage(argc, argv, s);
            exit(0);
            break;
        case 'o':
            free(s->outFile);
            s->outFile = strdup(optarg);
            assert(s->outFile != NULL);
            break;
        case 'n':
            s->nIter = atoi(optarg);
            s->iter_type = DW_ITER_FIXED;
            break;
        case 'c':
            s->nThreads_FFT = atoi(optarg);
            s->nThreads_OMP = atoi(optarg);
            break;
        case 'i':
            s->iterdump = 1;
            break;
        case 'I':
            s->iterdump = atoi(optarg);
            break;
        case 'l':
            s->verbosity = atoi(optarg);
            break;
        case 't':
            dw_unittests();
            exit(0);
            break;
        case 's':
            s->tiling_maxSize = atoi(optarg);
            break;
        case 'S':
            s->scaling = atof(optarg);
            break;
        case 'p':
            s->tiling_padding = atoi(optarg);
            s->tilepad_set = 1;
            break;
        case 'u':
            free(s->tempFolder);
            s->tempFolder = strdup(optarg);
            break;
        case 'w':
            s->overwrite = 1;
            break;
        case 'f':
            free(s->prefix);
            s->prefix = malloc(strlen(optarg) + 1);
            assert(s->prefix != NULL);
            strcpy(s->prefix, optarg);
            prefix_set = 1;
            break;
        case 'm':
            explicit_method=1;
            known_method = 0;
            if(strcmp(optarg, "rl") == 0)
            {
                s->method = DW_METHOD_RL;
                if(prefix_set == 0)
                {
                    sprintf(s->prefix, "rl");
                }
                s->fun = &deconvolve_rl;
                known_method = 1;
            }
            if(strcmp(optarg, "id") == 0)
            {
                s->method = DW_METHOD_ID;
                if(prefix_set == 0)
                {
                    sprintf(s->prefix, "id");
                }
                s->fun = &deconvolve_identity;
                known_method = 1;
            }
            if(strcmp(optarg, "shb") == 0)
            {
                s->method = DW_METHOD_SHB;
                if(prefix_set == 0)
                {
                    sprintf(s->prefix, "shb");
                }
                s->fun = &deconvolve_shb;
                known_method = 1;
            }
#ifdef OPENCL
            if(strcmp(optarg, "shbcl") == 0)
            {
                s->method = DW_METHOD_SHBCL;
                if(prefix_set == 0)
                {
                    sprintf(s->prefix, "shbcl");
                }
                s->fun = &deconvolve_shb_cl;
                known_method = 1;
            }
            if(strcmp(optarg, "shbcl2") == 0)
            {
                s->method = DW_METHOD_SHBCL2;
                if(prefix_set == 0)
                {
                    sprintf(s->prefix, "shbcl2");
                }
                s->fun = &deconvolve_shb_cl2;
                known_method = 1;
            }
#endif
            if(strcmp(optarg, "shbcuda") == 0)
            {
#ifdef DW_CUDA
                s->method = DW_METHOD_SHBCUDA;
                s->fun = &deconvolve_shb;
                if(!prefix_set) sprintf(s->prefix, "shbcuda");
                known_method = 1;
#else
                fprintf(stderr, "Rebuild with -DENABLE_CUDA=ON to use shbcuda\n");
                exit(EXIT_FAILURE);
#endif
            }
            if(known_method == 0)
            {
                fprintf(stderr, "--method %s is unknown. Please specify ",  optarg);
#ifdef OPENCL
                fprintf(stderr, "shbcl, shbcl2, ");
#endif
                fprintf(stderr, "shb (default), rl or id\n");
                exit(EXIT_FAILURE);
            }
            break;
        case 'x':
            s->xycropfactor = atof(optarg);
            if(s->xycropfactor > 1 || s->xycropfactor < 0)
            {
                fprintf(stderr, "The crop factor in x and y has to be => 0 and < 1\n");
                exit(1);
            }
            break;
        case 'R':
            s->refFile = strdup(optarg);
            break;
        case 'T':
            s->onetile = 1;
            break;
        case 'X':
            s->experimental1 = 1;
            break;
        case 'Z':
            s->zcrop = atoi(optarg);
            break;
        default:
            fprintf(stderr, "dw got an unknown command line argument. Exiting!\n");
            exit(EXIT_FAILURE);
        }
    }

    // Parse all options first: an explicit method wins in either argument order.
    if(auto_gpu && !explicit_method) s->auto_gpu=1;
    if(s->nIter!=0){
        if(auto_gpu && !explicit_method) dw_opts_enable_gpu(s);
#ifdef DW_CUDA
        if(explicit_method && s->method==DW_METHOD_SHBCUDA && !gpu_probe()){
            fprintf(stderr,"CUDA unavailable; use --gpu for automatic fallback.\n");
            exit(EXIT_FAILURE);
        }
#endif
#ifdef OPENCL
        if(explicit_method && (s->method==DW_METHOD_SHBCL || s->method==DW_METHOD_SHBCL2)
           && clu_probe(s->cl_device,0)<0){
            fprintf(stderr,"OpenCL device %d unavailable; use --gpu for automatic fallback.\n",s->cl_device);
            exit(EXIT_FAILURE);
        }
#endif
    }
    /* Take care of the positional arguments */
    if(optind + 2 != argc)
    {
        printf("Deconwolf: To few input arguments.\n");
        printf("See `%s --help` or `man dw`.\n", argv[0]);
        exit(EXIT_FAILURE);
    }

#ifdef WINDOWS
    /* TODO, see GetFullPathNameA in fileapi.h */
    s->imFile = strdup(argv[optind]);
    s->psfFile = strdup(argv[++optind]);
#else

    errno = 0;
    s->imFile = realpath(argv[optind], 0);
    if(s->imFile == NULL)
    {
        int err = errno;
        printf("Can't use %s as input image\n", argv[optind]);
        printf("Error %d : %s\n", err, strerror(err));
        exit(EXIT_FAILURE);
    }

    errno = 0;
    s->psfFile = realpath(argv[++optind], 0);
    if(s->psfFile == NULL)
    {
        int err = errno;
        printf("Can't use %s as psf\n", argv[optind]);
        printf("Error %d : %s\n", err, strerror(err));
        exit(EXIT_FAILURE);
    }
#endif
}




void fsetzeros(const char * fname, size_t N)
/* Create a new file and fill it with N bytes of zeros
 */
{
    size_t bsize = 1024*1024;
    char * buffer = malloc(bsize);
    assert(buffer != NULL);
    memset(buffer, 0, bsize);
    FILE * fid = fopen(fname, "wb");
    if(fid == NULL)
    {
        fprintf(stderr, "%s (%d): Unable to open %s\n",
                __FILE__, __LINE__, fname);
        exit(EXIT_FAILURE);
    }
    size_t written = 0;
    while(written + bsize < N)
    {
        fwrite(buffer, bsize, 1, fid);
        written += bsize;
    }
    //  printf("\r %zu / %zu \n", written, N); fflush(stdout);

    fwrite(buffer, N-written, 1, fid);
    fclose(fid);
    free(buffer);
}

void benchmark_write(dw_opts * s, int iter, double fMSE,
                     const float * x0, // current guess of work size
                     const int64_t M, const int64_t N, const int64_t P,
                     const int64_t wM, const int64_t wN, const int64_t wP)
{
    if(s->tsv == NULL)
    {
        return;
    }

    float * x = fim_subregion(x0, wM, wN, wP, M, N, P);

    size_t MNP = M*N*P;
    double KL = 0;
    if(s->ref != NULL)
    {
        for(size_t kk = 0; kk<MNP; kk++)
        {
            if(s->ref[kk] > 0)
            {
                KL += log( x[kk]/s->ref[kk]) * x[kk];
            }
        }
    }
    // fim_subregion uses the aligned FIM allocator on Windows.
    fim_free(x);
    struct timespec tnow;
    dw_gettime(&tnow);
    double time = clockdiff(&tnow, &s->tstart);
    fprintf(s->tsv, "%d\t%f\t%f\t%f\n", iter, time, fMSE, KL);

    return;
}

float getErrorX(const float * restrict y, const float * restrict g, const int64_t M, const int64_t N, const int64_t P, const int64_t wM, const int64_t wN, const int64_t wP)
{
    /* Same as getError with the difference that G is expanded to MxNxP */
    if(M > wM || N > wN || P > wP)
    {
        fprintf(stderr,"Something is funky with the dimensions of the images.\n");
        exit(-1);
    }

    double e = 0;
    for(size_t c = 0; c < (size_t) P; c++)
    {
        for(size_t b = 0; b < (size_t) N; b++)
        {
            for(size_t a = 0; a < (size_t) M; a++)
            {
                double yval = y[a + b*wM + c*wM*wN];
                double gval = g[a + b*wM + c*wM*wN];
                e+=pow(yval-gval, 2);
            }
        }
    }
    e/=(M*N*P);
    return (float) e;
}


float getError_idiv(const float * restrict y, const float * restrict g,
                    const int64_t M, const int64_t N, const int64_t P,
                    const int64_t wM, const int64_t wN, const int64_t wP)
{
    /* Csiszar’s I-Divergence between the input, y, and the forward propagated
     * current guess */

    if(M > wM || N > wN || P > wP)
    {
        fprintf(stderr, "Something is funky with the dimensions of the images.\n");
        exit(-1);
    }
    float idiv = 0;
#pragma omp parallel for reduction(+: idiv)
    for(int64_t c = 0; c<P; c++)
    {
        for(int64_t b = 0; b<N; b++)
        {
            for(int64_t a = 0; a<M; a++)
            {
                float obs =  y[a + b*wM + c*wM*wN];
                float est = g[a + b*M + c * M*N];
                if(est > 0)
                {
                    idiv += obs*logf(obs/est) - obs + est;
                }
            }
        }
    }

    float idiv_mean = idiv / (float) (M*N*P);
    return idiv_mean;
}

/* Return the "error" or distance between the input image and the
   current guess convolved with the PSF. Also known as the forward
   error */
float getError(const float * restrict y, const float * restrict g,
               const int64_t M, const int64_t N, const int64_t P,
               const int64_t wM, const int64_t wN, const int64_t wP,
               dw_metric metric)
{
    /* Idiv is a better distance measurement but it takes longer to
       calculate due to the log function.
       These calculations needs to be done with double precision or the results
       will look different depending on the number of threads used (cancellation)
    */

    float error = 0;
    switch(metric)
    {
    case DW_METRIC_MSE:
        error = get_fMSE(y, g, M, N, P, wM, wN, wP);
        break;
    case DW_METRIC_IDIV:
        error = get_fIdiv(y, g, M, N, P, wM, wN, wP);
        break;
    }

    return error;
}

float get_fMSE(const float * restrict y, const float * restrict g,
               const int64_t M, const int64_t N, const int64_t P,
               const int64_t wM, const int64_t wN, const int64_t wP)
{
    /* Mean squared error between the input, y, and the forward propagated
     * current guess */

    if(M > wM || N > wN || P > wP)
    {
        fprintf(stderr, "Something is funky with the dimensions of the images.\n");
        exit(-1);
    }
    double e = 0;
    //#pragma omp parallel for reduction(+: e) shared(y, g)
    for(int64_t c = 0; c<P; c++)
    {
        for(int64_t b = 0; b<N; b++)
        {
            for(int64_t a = 0; a<M; a++)
            {
                double yval = y[a + b*wM + c*wM*wN];
                double gval = g[a + b*M + c * M*N];
                e += pow(yval-gval, 2);
            }
        }
    }

    double mse = e / (double) (M*N*P);
    return (double) mse;
}

float get_fIdiv(const float * restrict y, const float * restrict g,
                const int64_t M, const int64_t N, const int64_t P,
                const int64_t wM, const int64_t wN, const int64_t wP)
{
    /* Mean squared error between the input, y, and the forward propagated
     * current guess */

    if(M > wM || N > wN || P > wP)
    {
        fprintf(stderr, "Something is funky with the dimensions of the images.\n");
        exit(-1);
    }
    double I = 0;
#pragma omp parallel for reduction(+: I) shared(y, g)
    for(int64_t c = 0; c<P; c++)
    {
        for(int64_t b = 0; b<N; b++)
        {
            for(int64_t a = 0; a<M; a++)
            {
                double yval = y[a + b*wM + c*wM*wN];
                double gval = g[a + b*M + c * M*N];
                if(yval > 0 && gval > 0)
                {
                    I += gval*logf(gval/yval) - (gval-yval);
                }
            }
        }
    }

    double mI = I / (double) (M*N*P);
    return (float) mI;
}


void putdot(const dw_opts *s)
{
    if(s->verbosity > 0)
    {
        if(s->color)
        {
            printf(ANSI_COLOR_GREEN "." ANSI_COLOR_RESET);
        } else {
            printf(".");
        }
        fflush(stdout);
    }
    return;
}

float getError_ref(const float * restrict y,
                   const float * restrict g,
                   int64_t M, int64_t N, int64_t P,
                   int64_t wM, int64_t wN, int64_t wP)
{
    /* Note: this is just for comparison with getError, not used
     * in production
     **/
    if(M > wM || N > wN || P > wP)
    {
        fprintf(stderr, "Something is funky with the dimensions of the images.\n");
        exit(-1);
    }


    double e = 0;
    for(int64_t c = 0; c<P; c++)
    {
        for(int64_t b = 0; b<N; b++)
        {
            for(int64_t a = 0; a<M; a++)
            {
                double yval = y[a + b*wM + c*wM*wN];
                double gval = g[a + b*M + c * M*N];
                e+=pow(yval-gval, 2);
            }
        }
    }

    e/=(M*N*P);
    return (float) e;
}



void dw_usage(__attribute__((unused)) const int argc, char ** argv, const dw_opts * s)
{
    printf("usage: %s [<options>] image.tif psf.tif\n", argv[0]);

    printf("\n");
    printf(" Options:\n");
    printf("  --version\n\t"
           "Show version info\n");
    printf("  --help\n\t"
           "Show this message\n");
    printf("  --out file\n\t"
           "Specify output image name. If not set the input image will be prefixed\n\t"
           "with dw_.\n");
    printf("  --iter N\n\t"
           "Specify the number of iterations to use (default: %d)\n", s->nIter);
    printf("  --gpu\n\t"
           "Try CUDA, then OpenCL GPU, then CPU. Explicit --method overrides --gpu.\n");
    printf("  --cldevice n\n\t"
           "Select OpenCL device #n (zero-based); with --gpu skip CUDA.\n");
    printf("  --threads N\n\t"
           "Specify the number of CPU threads to use\n");
    printf("  --verbose N\n\t"
           "Set verbosity level (default: %d)\n", s->verbosity);
    printf("  --test\n\t"
           "Run unit tests\n");
#ifdef DW_CUDA
    printf("  --cuda-latest\n\tSave the latest update with shbcuda or --gpu, including fallback.\n");
    printf("  --cuda-profile\n\tLog host phases and CUDA event timings when using CUDA.\n");
    printf("  --cuda-fft-auto\n\tTune FFT grids within the first fitting CUDA layout (bq 1/2); results may change.\n");
#endif
    printf("  --tilesize N\n\t"
#ifdef DW_CUDA
           "CUDA default: automatic VRAM sizing. Use 0 to force full volume.\n\t"
#endif
           "Enables tiling mode and sets the largest tile size\n\t"
           "to N voxels in x and y.\n");
    printf("  --tilepad N\n\t"
           "Sets the tiles to overlap by N voxels in tile mode \n\t"
           "(default: 192 for CUDA SHB, %d otherwise)\n", s->tiling_padding);
    printf("  --prefix str\n\t"
           "Set the prefix of the output files (default: '%s')\n",
           s->prefix);
    printf("  --overwrite\n\t"
           "Allows deconwolf to overwrite already existing output files\n");

    printf("  --psigma s\n\t"
           "Pre filter the image with a Gaussian filter of sigma=s while Anscombe\n\t"
           "transformed\n");

    printf("  --cz n\n\t"
           "remove n zplanes from the top and bottom of the image.\n\t"
           "has no effect when tiling is used\n");

    printf("  --az n\n\t"
           "Automatically crop the image to n z-planes. The plane with the largest\n\t"
           "will be placed in the centre.\n\t"
           "has no effect when tiling is used\n");

    printf("  --bq Q\n\t"
           "Set border handling to \n\t"
           "0 'none' i.e. periodic\n\t"
           "1 'compromise', or\n\t"
           "2 'normal' which is default\n");
    printf("  --periodic\n\t"
           "Equivalent to --bq 0\n");

    printf("  --scale s\n\t"
           "Set the scaling factor for the output image manually to s.\n\t"
           "Warning: Might cause clipping or discretization artifacts\n\t"
           "This option is only used when the output format is 16-bit (i.e. \n\t"
           "not with --float)\n");
    printf("  --float\n\t"
           "Set output format to 32-bit float (default is 16-bit \n\t"
           "int) and disable scaling\n");
    printf("  --bg l\n\t"
           "Set background level, l (overrides automatic estimation)\n");
#ifdef DW_CUDA
    printf("\tTiled CUDA SHB estimates one background for the entire image.\n");
#endif
    printf("  --offset l\n\t"
           "Set a positive offset that will be added to the image during\n\t"
           "processing and remove before saving to disk. Can help to mitigate\n\t"
           "some of the detector noise (non-Poissonian)\n");
    printf("  --flatfield image.tif\n\t"
           "Use a flat field correction image. Deconwolf will divide each plane of\n\t"
           "the input image, pixel by pixel, by this correction image.\n");
    printf("  --lookahead N\n\t"
           "Try to do a speed-for-memory trade off by using a N pixels larger\n\t"
           "job size that is better suited for FFT.\n");
    printf("  --method name\n\t"
           "Select a method: rl, shb, id"
#ifdef OPENCL
           ", shbcl, shbcl2"
#endif
#ifdef DW_CUDA
           ", shbcuda (NVIDIA CUDA)"
#endif
           "\n");
    printf("  --start_id\n\t"
           "Set the input image as the initial guess\n");
    printf("  --start_flat\n\t"
           "Use the average of the input image as the initial guess. Default\n");
    printf("  --start_lp\n\t"
           "Use a low passed version of the input image as the initial guess.\n");
    printf("  --noplan\n\t"
           "Don't use any planning optimization for fftw3\n");
    printf("  --no-inplace\n\t"
           "Disable in-place FFTs (for fftw3), uses more\n\t"
           "memory but could potentially be faster for some problem sizes.\n");
    printf("  --tempdir\n\t"
           "Specify the folder where temporary files should be written\n\t"
           "Can also be specified via the environmental variable DW_TEMPDIR\n");
    return;
}




double clockdiff(struct timespec* end, struct timespec * start)
{
    double elapsed = (end->tv_sec - start->tv_sec);
    elapsed += (end->tv_nsec - start->tv_nsec) / 1000000000.0;
    return elapsed;
}


void testfinite(float * x, size_t N)
{
    for(size_t kk = 0; kk<N; kk++)
    {
        if(!isfinite(x[kk]))
        {
            printf("Not finite\n");
            exit(1);
        }
    }
}





float * psf_autocrop_centerZ(float * psf, int64_t * pM, int64_t * pN, int64_t * pP,  // psf and size
                             dw_opts * s)
{

    const int64_t m = pM[0];
    const int64_t n = pN[0];
    const int64_t p = pP[0];

    const int64_t midm = (m-1)/2;
    const int64_t midn = (n-1)/2;
    const int64_t midp = (p-1)/2;

    //  printf("m: %d, n:%d, p:%d\n", m, n, p);
    //  printf("midm: %d, midn: %d, midp: %d\n", midm, midn, midp);

    float maxvalue = -INFINITY;
    int64_t maxp = -1;

    for(int64_t pp = 0; pp<p; pp++)
    {
        size_t idx = midm + midn*m + pp*m*n;
        if(psf[idx] > maxvalue)
        {
            maxp = pp;
            maxvalue = psf[idx];
        }
    }

    if(maxp == midp)
    {
        if(s->verbosity > 2)
        {
            printf("PSF is Z-centered :)\n");
        }
        return psf;
    }


    int64_t m0 = 0, m1 = m-1;
    int64_t n0 = 0, n1 = n-1;
    int64_t p0 = maxp, p1 = maxp;

    while(p0 > 1 && p1+2 < p)
    {
        p0--; p1++;
    }
    if(s->verbosity > 0)
    {
        printf("PSF has %" PRId64 " slices\n", p);
        printf("brightest at plane %" PRId64 "\n", maxp);
        printf("Selecting Z-planes: %" PRId64 " -- %" PRId64 "\n", p0, p1);
    }

    fprintf(s->log, "Selecting Z-planes %" PRId64 " -- %" PRId64 "\n", p0, p1);

    float * psf_cropped = fim_get_cuboid(psf, m, n, p,
                                         m0, m1, n0, n1, p0, p1);
    free(psf);
    pP[0] = p1-p0+1;
    return psf_cropped;

}

float * psf_autocrop_byImage(float * psf,/* psf and size */
                             int64_t * pM, int64_t * pN, int64_t * pP,
                             int64_t M, int64_t N, int64_t P, /* image size */
                             dw_opts * s)
{

    /* Purpose:
     * For bq=0
     *  Crop the PSF so it is not larger than the image.
     * For bq > 0
     *   Crop the PSF if it is more
     *   than 2x the size of the image in any dimension.
     */

    const int64_t m = pM[0];
    const int64_t n = pN[0];
    const int64_t p = pP[0];


    /* Optimal size */
    int64_t mopt = (M-1)*2 + 1;
    int64_t nopt = (N-1)*2 + 1;
    int64_t popt = (P-1)*2 + 1;

    if(s->borderQuality == 0)
    {
        mopt = M;
        nopt = N;
        popt = P;
    }

    if(p < popt)
    {
        dw_print_warning(stdout);
        fprintf(stdout, "The PSF has only %" PRId64
                " slices, %" PRId64 " would be better.\n", p, popt);
        fprintf(s->log, "WARNING: The PSF has only %" PRId64 " slices, %" PRId64 " would be better.\n", p, popt);
        return psf;
    }

    if((p % 2) == 0)
    {
        if(s->verbosity > 0)
        {
            fprintf(stderr, " ! The PSF should have odd number of slices\n");
            fprintf(stderr, "   Possibly it will be auto-cropped wrong\n");
        }
        fprintf(s->log, " ! The PSF should have odd number of slices\n");
        fprintf(s->log, "   Possibly it will be auto-cropped wrong\n");
    }


    if(m > mopt || n > nopt || p > popt)
    {
        int64_t m0 = 0, m1 = m-1;
        int64_t n0 = 0, n1 = n-1;
        int64_t p0 = 0, p1 = p-1;
        if(m > mopt)
        {
            m0 = (m-mopt)/2;
            m1 = m1-(m-mopt)/2;
        }
        if(n > nopt)
        {
            n0 = (n-nopt)/2;
            n1 = n1-(n-nopt)/2;
        }
        if(p > popt)
        {
            p0 = (p-popt)/2;
            p1 = p1-(p-popt)/2;
        }
        if(s->verbosity > 2)
        {
            printf("! %" PRId64 " %" PRId64 " : %" PRId64 " %" PRId64 " : %" PRId64 " %" PRId64 "\n", m0, m1, n0, n1, p0, p1);
        }
        float * psf_cropped = fim_get_cuboid(psf, m, n, p,
                                             m0, m1, n0, n1, p0, p1);
        fim_free(psf);

        pM[0] = m1-m0+1;
        pN[0] = n1-n0+1;
        pP[0] = p1-p0+1;

        if(s->verbosity > 0)
        {
            fprintf(stdout, "PSF Z-crop [%" PRId64 " x %" PRId64 " x %" PRId64 "] -> [%" PRId64 " x %" PRId64 " x %" PRId64 "]\n",
                    m, n, p, pM[0], pN[0], pP[0]);
        }
        fprintf(s->log, "PSF Z-crop [%" PRId64 " x %" PRId64 " x %" PRId64 "] -> [%" PRId64 " x %" PRId64 " x %" PRId64 "]\n",
                m, n, p, pM[0], pN[0], pP[0]);

        return psf_cropped;
    } else {
        return psf;
    }
}

float * psf_autocrop_XY(float * psf, int64_t * pM, int64_t * pN, int64_t * pP,  // psf and size
                        __attribute__((unused))    int64_t M,
                        __attribute__((unused)) int64_t N,
                        __attribute__((unused)) int64_t P, // image size
                        dw_opts * s)
{
    int64_t m = pM[0];
    int64_t n = pN[0];
    int64_t p = pP[0];

    // Find the y-z plane with the largest sum
    float maxsum = 0;
    for(int64_t xx = 0; xx<pM[0]; xx++)
    {
        float sum = 0;
        for(int64_t yy = 0; yy<pN[0]; yy++)
        {
            for(int64_t zz = 0; zz<pP[0]; zz++)
            {
                sum += psf[xx + yy*pM[0] + zz*pM[0]*pN[0]];
            }
        }
        sum > maxsum ? maxsum = sum : 0;
    }

    //  printf("X maxsum %f\n", maxsum);

    int64_t first=-1;
    float sum = 0;

    while(sum < s->xycropfactor * maxsum)
    {
        first++;
        sum = 0;
        int64_t xx = first;
        for(int64_t yy = 0; yy<pN[0]; yy++)
        {
            for(int64_t zz = 0; zz<pP[0]; zz++)
            {
                sum += psf[xx + yy*pM[0] + zz*pM[0]*pN[0]];
            }
        }
    }

    if(first < 1)
    {
        if(s->verbosity > 1)
        {
            printf("PSF X-crop: Not cropping\n");
        }
        return psf;
    }

    // Benchmark FFTW to figure out a good compromise between cropping
    // and a size that will be fast for fftw.
    if(s->lookahead > 0)
    {
        fprintf(s->log, "> Testing lookahead up to %d\n", s->lookahead);
        printf("Suggested PSF size: %" PRId64 "\n", pM[0] - 2*first);
        int64_t imsize = M + (pM[0]-1) - 2*first;
        int64_t imsize_max = M + (pM[0]-1);
        printf("Gives images size: %" PRId64 " -- %" PRId64 "\n", imsize, imsize_max);
        if(imsize_max - imsize > s->lookahead)
        {
            imsize_max = imsize+s->lookahead;
        }
        printf("lookahead gives: images size: %" PRId64 " -- %" PRId64 "\n", imsize, imsize_max);

        double * times = fft_bench_1d(imsize, imsize_max, 100);
        int bestAdd = 0;
        double bestTime = INFINITY;
        for(int kk = imsize; kk<= imsize_max; kk+=2)
        {
            if(times[kk-imsize] < bestTime)
            {
                bestTime = times[kk-imsize];
                bestAdd = (kk-imsize)/2;
            }
            printf("job x-size: %d: %f\n", kk, times[kk-imsize]);
        }
        fflush(stdout);
        double gain = times[0]/bestTime;
        fprintf(s->log, "Lookahead gain: %f\n", gain);
        if(s->verbosity > 1)
        {
            printf("Lookahead gain: %f\n", gain);
        }
        free(times);
        first = first-bestAdd;
    }

    /* Allocated with fftwf */
    float * crop = fim_get_cuboid(psf, pM[0], pN[0], pP[0],
                                  first, pM[0] - first -1,
                                  first, pN[0] - first -1,
                                  0, pP[0]-1);
    pM[0] -= 2*first;
    pN[0] -= 2*first;

    if(s->verbosity > 0)
    {
        fprintf(stdout, "PSF XY-crop [%" PRId64 " x %" PRId64 " x %" PRId64 "] -> [%" PRId64 " x %" PRId64 " x %" PRId64 "]\n",
                m, n, p, pM[0], pN[0], pP[0]);
    }
    fprintf(s->log, "PSF XY-crop [%" PRId64 " x %" PRId64 " x %" PRId64 "] -> [%" PRId64 " x %" PRId64 " x %" PRId64 "]\n",
            m, n, p, pM[0], pN[0], pP[0]);

    fim_free(psf);
    return crop;
}

float * psf_autocrop(float * psf, int64_t * pM, int64_t * pN, int64_t * pP,  // psf and size
                     int64_t M, int64_t N, int64_t P, // image size
                     dw_opts * s)
{
    float * p = psf;
    assert(pM[0] > 0);

    /* Crop the PSF if it is larger than necessary */
    p = psf_autocrop_byImage(p, pM, pN, pP,
                             M, N, P,
                             s);

    /* Crop the PSF by removing outer planes that has very little information.
     * Only if the PSF is larger than the image in some dimension. */
    if((s->borderQuality > 0))
    {
        if(s->xycropfactor > 0)
        {
            p = psf_autocrop_XY(p, pM, pN, pP, M, N, P, s);
        }
    }
    assert(pM[0] > 0);
    assert(p != NULL);
    return p;
}


// File I/O and tiling are host work, outside the CUDA event timeline.
static void profile_host(dw_opts *s, struct timespec *start, const char *phase)
{
    if(!s->cuda_profile || s->method!=DW_METHOD_SHBCUDA) return;
    struct timespec now;
    dw_gettime(&now);
    if(phase) fprintf(s->log,"PROFILE host %s %.6f\n",phase,timespec_diff(&now,start));
    *start=now;
}

#ifdef DW_CUDA
static i64 expanded_dim(i64,i64,int);

// Read the same float samples as tiling_get_tile_raw, once in image order.
// Bounded storage keeps this usable even when assembly falls back to disk.
static float cuda_image_stats(const char *path, size_t remaining, float offset, double *total)
{
    const size_t chunk=1024*1024;
    FILE *f=fopen(path,"rb");
    float *buf=fim_malloc(chunk*sizeof(*buf));
    if(!f || !buf || !remaining){
        fprintf(stderr,"CUDA: cannot read the image for background estimation\n");
        exit(EXIT_FAILURE);
    }
    float minimum=INFINITY;
    while(remaining){
        size_t n=remaining<chunk ? remaining : chunk;
        if(fread(buf,sizeof(*buf),n,f)!=n){
            fprintf(stderr,"CUDA: incomplete raw image during background estimation\n");
            exit(EXIT_FAILURE);
        }
        float m=fim_min(buf,n);
        if(m<minimum) minimum=m;
        // Match the offset rounding seen by the untiled SHB initializer.
        if(total){
            if(offset>0) fim_add_scalar(buf,n,offset);
            // fim_sum returns float. Avoid rounding every chunk separately.
            for(size_t j=0;j<n;j++) *total+=buf[j];
        }
        remaining-=n;
    }
    fclose(f);
    fim_free(buf);
    // The normal SHB minimum sees offset-adjusted samples. Addition of a
    // constant preserves their ordering, so only the minimum needs shifting.
    return shb_auto_background(minimum+offset);
}

// Keep the global optical support unless a circular or BQ1 grid cannot
// represent it. Only those exceptional shapes need a tile-specific crop.
static int fits_global_psf(i64 m,i64 n,i64 p,i64 u,i64 v,i64 w,int bq)
{
    if(!bq) return u<=m && v<=n && w<=p;
    return bq==2 || (u<=2*m-1 && v<=2*n-1 && w<=2*p-1);
}

// Preserve the selected FFTs: budget the accumulator only from space left
// after the largest actual tile, including cuFFT scratch and driver reserve.
static dw_assembly *try_assembly(dw_opts *s,tiling *T,const float *psf,i64 pM,i64 pN,i64 pP)
{
    if(s->nIter==0 || s->fulldump || s->onetile || getenv("DW_DISABLE_CUDA_CROP") ||
       getenv("DW_DISABLE_CUDA_ASSEMBLY")) return NULL;
    size_t budget=dw_cuda_budget(gpu_free_bytes());
    dw_tile_plan plan={T->M,T->N,T->P,T->maxSize,T->overlap,T->nTiles,budget};
    int bq=s->borderQuality;
    for(int i=0;i<T->nTiles;i++){
        tile *t=T->tiles[i];
        i64 m=t->xsize[0],n=t->xsize[1],p=T->P;
        if(t->xpos[4]!=0 || t->xsize[2]!=p) return NULL;
        if(gpu_tile_repeat(&plan,m,n)) continue;
        if(plan.unique==32) return NULL;
        i64 u=pM,v=pN,w=pP;
        if(!fits_global_psf(m,n,p,u,v,w,bq)){
            dw_opts quiet=*s;
            quiet.verbosity=0;
            float *copy=fim_copy(psf,u*v*w);
            copy=psf_autocrop(copy,&u,&v,&w,m,n,p,&quiet);
            fim_free(copy);
        }
        i64 a=expanded_dim(m,u,bq),b=expanded_dim(n,v,bq),c=expanded_dim(p,w,bq);
        size_t need;
        double ms=0;
        if(s->cuda_fft_auto && bq>0){
            need=gpu_choose_grid(&s->cuda_choices,&s->cuda_plans,m,n,p,&a,&b,&c,
                                 bq,budget,&ms,s->log,NULL);
            if(ms<=0) return NULL;
        } else {
            need=gpu_fixed_grid(NULL,m,n,p,a,b,c,bq>0,budget,NULL);
        }
        if(need>=budget) return NULL;
        gpu_tile_measure(&plan,m,n,need,ms);
    }
    if(!gpu_tiles_fit(&plan)) return NULL;
    // Keep the accumulator charged against the job cap for all cached
    // and newly planned tiles. Disk fallback leaves the cap unchanged.
    dw_assembly *acc=gpu_plan_assembly(T->M,T->N,T->P,budget,plan.peak,
                                       &s->cuda_layout_budget,s->log);
    if(acc){
        for(int i=0;i<T->nTiles;i++)
            gpu_assembly_weights(acc,T->tiles[i]->pos,T->tiles[i]->xpos);
    }
    return acc;
}
#endif

static int
deconvolve_tiles(const int64_t M, const int64_t N, const int64_t P,
                 float * restrict psf, const int64_t pM, const int64_t pN, const int64_t pP,
                 dw_opts * s)
{
    ftif_t * ftif = fim_tiff_new(s->log, s->verbosity);

    tiling * T = tiling_create(M,N,P, s->tiling_maxSize, s->tiling_padding);
    if( T == NULL)
    {
        fprintf(stderr, "Tiling failed, please check your settings\n");
        exit(1);
    }

    if( T->nTiles == 1)
    {
        fprintf(stderr, "\n"
                "ERROR: Only one tile! Please omit the `--tilesize` parameter if "
                "that is what you intended to to or decrease the value if you "
                "want to process the image in tiles."
                "\n\n");
        exit(1);
    }

    if(s->verbosity > 0)
    {
        printf("-> Divided the [%" PRId64 " x %" PRId64 " x %" PRId64 "] image into %d tiles\n", M, N, P, T->nTiles);
    }

    /* File names:
       raw_source: The image image as raw pixel data.
       raw_target: The deconvolved tiles as raw pixel data.
    */
    char * tempdir = s->tempFolder;
    if(tempdir == NULL)
    {
        tempdir = dw_dirname(s->outFile);
    }

    // TODO: On WIN32 we need to use _mktemp_s since tempnam only use the
    // folder as a fallback when no system temp folder is available.
    char * raw_source = dw_tempfile(tempdir);
    if(raw_source == NULL)
    {
        fprintf(stderr,
                "Unable to create the name for the temporary file to "
                "hold the input data\n");
        exit(EXIT_FAILURE);
    }
    char * raw_target = dw_tempfile(tempdir);
    /* Both filenames own their paths. Only the default directory was
       allocated here; a configured tempFolder still belongs to dw_opts. */
    if(s->tempFolder == NULL) free(tempdir);
    if(raw_target == NULL)
    {
        fprintf(stderr,
                "Unable to create the name for the temporary file to "
                "hold the output data\n");
        exit(EXIT_FAILURE);
    }

    // printf("DEBUG\n\nraw_source = %s, raw_target = %s\n\n", raw_source, raw_target);

    if(s->verbosity > 1)
    {
        printf("Initializing %s to 0\n", raw_target); fflush(stdout);
    }
    struct timespec stamp;
    profile_host(s,&stamp,NULL);
#ifdef DW_CUDA
    if(s->method==DW_METHOD_SHBCUDA){
        s->cuda_assembly=try_assembly(s,T,psf,pM,pN,pP);
        s->cuda_tile_count=T->nTiles;
        fprintf(s->log,"CUDA tile assembly: %s\n",s->cuda_assembly?"resident":"disk");
    }
#endif
    if(!s->cuda_assembly)
        fsetzeros(raw_target, (size_t) M* (size_t) N* (size_t) P*sizeof(float));
    profile_host(s,&stamp,"target_init");

    if(s->verbosity > 0)
    {
        printf("Dumping %s to %s (for quicker io)\n", s->imFile, raw_source);
    }

    if(fim_to_raw(s->imFile, raw_source)!=0){
        fprintf(stderr,"Cannot prepare tiled input: %s\n",s->imFile);
        exit(EXIT_FAILURE);
    }
    profile_host(s,&stamp,"input");
#ifdef DW_CUDA
    // Freeze only automatic tiled CUDA estimates, never a user's --bg.
    // Restore both fields after the loop: callers may reuse dw_opts.
    const int global_bg=s->method==DW_METHOD_SHBCUDA && s->bg_auto &&
                        s->nIter!=0 && !getenv("DW_DISABLE_CUDA_GLOBAL_BG");
    const float saved_bg=s->bg;
    // Experimental control: reproduce the untiled CPU flat start, not
    // the mean of the overlapping tiles or the optimized GPU FFT volume.
    const char *init=getenv("DW_CUDA_GLOBAL_INIT");
    s->cuda_global_init=s->method==DW_METHOD_SHBCUDA && s->nIter!=0 &&
        s->start_condition==DW_START_FLAT && init && strcmp(init,"1")==0;
    if(global_bg || s->cuda_global_init){
        double sum=0;
        float bg=cuda_image_stats(raw_source,(size_t)M*N*P,s->offset,
                                  s->cuda_global_init ? &sum : NULL);
        if(global_bg){
            s->bg=bg;
            s->bg_auto=0;
            fprintf(s->log,"CUDA global background: %.9g (offset %.9g)\n",s->bg,s->offset);
            if(s->verbosity>1) printf("CUDA global background: %.9g\n",s->bg);
        }
        if(s->cuda_global_init){
            int q=s->borderQuality;
            double volume=(double)expanded_dim(M,pM,q)*expanded_dim(N,pN,q)*expanded_dim(P,pP,q);
            s->cuda_flat_value=(float)sum/(float)volume;
            fprintf(s->log,"CUDA global flat start: %.9g\n",s->cuda_flat_value);
        }
        profile_host(s,&stamp,s->cuda_global_init?"global_stats":"global_background");
    }
#endif

    if(s->verbosity > 10){
        printf("Writing to imdump.tif\n");
        fim_tiff_imwrite_u16_from_raw(ftif, "imdump.tif", M, N, P, raw_source,
                                      NULL, s->scaling);
    }

    //fim_tiff_write_zeros(s->outFile, M, N, P);
    if(s->verbosity > 0)
    {
        printf("\n"); fflush(stdout);
    }

    int nTiles = T->nTiles;
    if(s->onetile == 1)
    {
        nTiles = 1;
        fprintf(s->log, "DEBUG: only the first tile to be deconvolved\n");
        fprintf(stdout, "DEBUG: only the first tile to be deconvolved\n");
    }

    for(int tt = 0; tt < nTiles; tt++)
    {
        float *tpsf=NULL;
        int64_t tpM = pM, tpN = pN, tpP = pP;

        if(s->verbosity > 0)
        {
            printf("-> Processing tile %d / %d\n", tt+1, T->nTiles);
            fprintf(s->log, "-> Processing tile %d / %d\n", tt+1, T->nTiles);
        }

        //    tictoc
        //   tic
        //float * im_tile = tiling_get_tile_tiff(T, tt, s->imFile);
        profile_host(s,&stamp,NULL);
        float * im_tile = tiling_get_tile_raw(T, tt, raw_source);
        profile_host(s,&stamp,"extract");
        //    toc(tiling_get_tile_tiff)

        int64_t tileM = T->tiles[tt]->xsize[0];
        int64_t tileN = T->tiles[tt]->xsize[1];
        int64_t tileP = T->tiles[tt]->xsize[2];

        if(s->verbosity > 10)
        {
            char * tfname = calloc(128, 1);
            assert(tfname != NULL);
            sprintf(tfname, "tile%03d.tif", tt);
            printf("writing to %s\n", tfname);
            fim_tiff_write(ftif, tfname, im_tile, NULL, tileM, tileN, tileP);
            free(tfname);
        }

#ifdef DW_CUDA
        // The CUDA SHB path reads but never modifies this shared kernel.
        if(s->method==DW_METHOD_SHBCUDA && s->nIter!=0 &&
           fits_global_psf(tileM,tileN,tileP,pM,pN,pP,s->borderQuality)){
            tpsf=psf;
            s->cuda_tile_psf=tpsf;
        } else
#endif
        {
            tpsf=fim_copy(psf,pM*pN*pP);
            fim_normalize_sum1(tpsf,tpM,tpN,tpP);
            tpsf=psf_autocrop(tpsf,&tpM,&tpN,&tpP,tileM,tileN,tileP,s);
            fim_normalize_sum1(tpsf,tpM,tpN,tpP);
        }

        if(s->offset > 0)
        {
            fim_add_scalar(im_tile, tileM*tileN*tileP, s->offset);
        }

        float * dw_im_tile = s->fun(im_tile, tileM, tileN, tileP, // input image and size
                                    tpsf, tpM, tpN, tpP, // psf and size
                                    s);
        fim_free(im_tile);
#ifdef DW_CUDA
        s->cuda_tile_psf=NULL;
        if(s->cuda_assembly){
            // Consume the padded iterate in place before the next tile
            // changes plans. Offset correction and clipping happen on CUDA.
            profile_host(s,&stamp,NULL);
            gpu_assembly_add(s->cuda_assembly,s->cuda_plans,T->tiles[tt]->pos,
                             T->tiles[tt]->xpos,s->offset,!s->cuda_latest,s->cuda_profile);
            profile_host(s,&stamp,"assemble");
            continue;
        }
#endif
        if(s->offset > 0)
        {
            fim_add_scalar(dw_im_tile, tileM*tileN*tileP, -s->offset);
            fim_project_positive(dw_im_tile, tileM*tileN*tileP);
        }
        if(s->verbosity > 1)
        {
            printf("Saving tile to disk\n");
        }
        profile_host(s,&stamp,NULL);
        tiling_put_tile_raw(T, tt, raw_target, dw_im_tile);
        profile_host(s,&stamp,"assemble");
        fim_free(dw_im_tile);
        // free(tpsf);
    }
#ifdef DW_CUDA
    s->cuda_global_init=0;
    s->cuda_flat_value=0;
    if(global_bg){
        s->bg_auto=1;
        s->bg=saved_bg;
    }
    if(s->cuda_assembly){
        profile_host(s,&stamp,NULL);
        gpu_assembly_finish(s->cuda_assembly,raw_target);
        s->cuda_assembly=NULL;
        profile_host(s,&stamp,"assembly_flush");
    }
#endif
    s->cuda_tile_count=0;
    tiling_free(T);
    profile_host(s,&stamp,NULL);
    free(T);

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

    // TODO: fim_from_raw( ... )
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
    profile_host(s,&stamp,"output");

    if(s->verbosity < 5)
    {
        remove(raw_target);
    } else {
        printf("Keeping %s for inspection, remove manually\n", raw_target);
    }

    if(s->verbosity > 2)
    {
        printf("freeing up\n");
    }
    free(raw_target);
    remove(raw_source);
    free(raw_source);
    fim_tiff_destroy(ftif);
    ftif = NULL;
    if(s->verbosity > 2)
    {
        printf("Done with tiling\n");
    }

    return EXIT_SUCCESS;
}



void timings()
{
    printf("-> Timings\n");
    tictoc
        int64_t M = 1024, N = 1024, P = 50;

#ifndef WINDOWS
    tic
        usleep(1000);
    toc(usleep_1000)
#endif
        tic
        float * V = fim_malloc(M*N*P*sizeof(float));
    toc(malloc)

        float * A = fim_malloc(M*N*P*sizeof(float));

    tic
        memset(V, 0, M*N*P*sizeof(float));
    toc(memset)
        memset(A, 0, M*N*P*sizeof(float));


    tic
        for(size_t kk = 0; kk < (size_t) M*N*P; kk++)
        {
            A[kk] = (float) rand()/(float) RAND_MAX;
        }
    toc(rand)

        // ---
        tic
        fftwf_plan p = fftwf_plan_dft_r2c_3d(P, N, M,
                                             V, NULL,
                                             FFTW_WISDOM_ONLY | FFTW_MEASURE);
    fftwf_destroy_plan(p);
    toc(fftwf_plan_create_and_destroy)


        // ---
        tic
        fim_flipall(V, A, M, N, P);
    toc(fim_flipall)

        // ---
        tic
        float e1 = getError_ref(V, A, M, N, P, M, N, P);
    toc(getError_ref)
        V[0]+= e1;

    tic
        float e2 = getError(V, A, M, N, P, M, N, P, DW_METRIC_MSE);
    toc(getError)
        V[0]+=e2;

    printf("e1: %f, e2: %f, fabs(e1-e2): %f\n", e1, e1, fabs(e1-e2));

    // ---
    tic
        float * S1 = fim_subregion(V, M, N, P, M-1, N-1, P-1);
    toc(fim_subregion)

        tic
        float * S2 = fim_subregion_ref(V, M, N, P, M-1, N-1, P-1);
    toc(fim_subregion_ref)
        printf("S1 - S2 = %f\n", getError(S1, S1, M-1, N-1, P-1, M-1, N-1, P-1, DW_METRIC_MSE));
    free(S1);
    free(S2);

    // ---
    tic
        fim_insert(V, M, N, P, A, M-1, N-1, P-1);
    toc(fim_subregion)

        tic
        fim_insert_ref(V, M, N, P, A, M-1, N-1, P-1);
    toc(fim_subregion_ref)

        // ---


        ((float volatile *)V)[0] = V[0];
    printf("V[0] = %f\n", V[0]);
    free(A);
    free(V);

}

void dw_unittests()
{
    fprint_peak_memory(stdout);
    timings();

    //fim_ut();
    fim_tiff_ut();
    fft_ut();
    printf("done\n");
}

void show_time(FILE * f)
{
    f == NULL ? f = stdout : 0;
    int buf_len = 256;
    char buf[256];

    time_t now = time(NULL);
    struct tm * ptm = localtime(&now);
    strftime(buf, buf_len, "%FT%T", ptm);

    fprintf(f, "%s\n", buf);
    return;
}

float * psf_makeOdd(float * psf, int64_t * pM, int64_t * pN, int64_t *pP)
{
    // Expand the psf so that it had odd dimensions it if doesn't already have that
    int64_t m = pM[0];
    int64_t n = pN[0];
    int64_t p = pP[0];
    int reshape = 0;
    if(m % 2 == 0)
    { m++; reshape = 1;}
    if(n % 2 == 0)
    { n++; reshape = 1;}
    if(p % 2 == 0)
    { p++; reshape = 1;}

    if(reshape == 0)
    {  return psf; }
    // printf("%d %d %d -> %d %d %d\n", pM[0], pN[0], pP[0], m, n, p);
    float * psf2 = fim_zeros(m*n*p);
    fim_insert(psf2, m, n, p, psf, pM[0], pN[0], pP[0]);
    free(psf);
    pM[0] = m;
    pN[0] = n;
    pP[0] = p;
    return psf2;
}


void dcw_init_log(dw_opts * s)
{
    if(s->log != NULL)
    {
        /* Something is already initialized as the sink for the log messages */
        return;
    }

    s->log = fopen(s->logFile, "w");
    if (s->log == NULL)
    {
        fprintf(stderr, "Unable to open %s for writing\n", s->logFile);
        fprintf(stderr,
                "Please check that you have permissions to write to the folder\n"
                "and that the drive is not full\n");
        exit(EXIT_FAILURE);
    }
    assert(s->log != NULL);
    show_time(s->log);
    dw_opts_fprint(s->log, s);
    dw_fprint_info(s->log, s);
}

void dcw_close_log(dw_opts * s)
{
    fprint_peak_memory(s->log);
    show_time(s->log);
    if( !s->leave_log_open )
    {
        fclose(s->log);
    }
}

double get_nbg(float * I, size_t N, float bg)
{ // count the number of pixels in the image
    // that are set to the background level
    double nbg = 0;
    for(size_t kk = 0; kk<N; kk++)
    {
        if(I[kk] == bg)
        {
            nbg++;
        }
    }
    return nbg;
}


int flatfieldCorrection(dw_opts * s, float * im, int64_t M, int64_t N, int64_t P)
{
    assert(M > 0);
    assert(N > 0);
    assert(P > 0);

    if(im == NULL || s == NULL)
    {
        fprintf(stderr, "flatfieldCorrection: called with NULL input\n");
        return EXIT_FAILURE;
    }

    if(s->flatfieldFile == NULL)
    {
        fprintf(stderr, "flatfieldCorrection: flatfieldFile is NULL\n");
        return EXIT_FAILURE;
    }

    printf("Applying flat field correction using %s\n",
           s->flatfieldFile);
    ttags * T = ttags_new();
    int64_t m = 0, n = 0, p = 0;
    float * C = fim_imread(s->flatfieldFile, T, &m, &n, &p, s->verbosity);
    ttags_free(&T);

    if(! ( (m==M) & (n==N) & (p==1) ) )
    {
        fprintf(stderr, "flatfieldCorrection: Image dimensions mismatch");
        return EXIT_FAILURE;
    }

    float minC = fim_min(C, m*n*p);
    if(minC <= 0)
    {
        fprintf(stderr, "flatfieldCorrection: %s contain value(s) <= 0. That is not allowed\n", s->flatfieldFile);
        return EXIT_FAILURE;
    }

    for(i64 zz = 0; zz<P; zz++)
    {
        for(i64 pos = 0; pos < M*N; pos++)
        {
            im[M*N*zz + pos] /= C[pos];
        }
    }
    free(C);

    return EXIT_SUCCESS;
}


static void prefilter(dw_opts * s,
                      float * im, int64_t M, int64_t N, int64_t P,
                      __attribute__((unused)) float * psf,
                      __attribute__((unused)) int64_t pM,
                      __attribute__((unused)) int64_t pN,
                      __attribute__((unused)) int64_t pP)
{

    if(s->psigma<= 0)
    {
        return;
    }

    fim_anscombe(im, M*N*P);
    fim_gsmooth(im, M, N, P, s->psigma);
    fim_ianscombe(im, M*N*P);

    return;
}

/** Create initial guess: the fft of an image that is 1 in MNP and 0
 * outside M, N, P is the dimension of the microscopic image
 *
 * Possibly more stable to use the mean of the input image rather than 1
 */
fftwf_complex * initial_guess(dw_fft * ff, const int64_t M, const int64_t N, const int64_t P,
                              const int64_t wM, const int64_t wN, const int64_t wP)
{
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
    //printf("writing to one.tif");
    //fim_tiff_write_float("one.tif", one, NULL, wM, wN, wP);
    //  writetif("one.tif", one, wM, wN, wP);

    // The mask is disposable, so let the FFT reuse its buffer when enabled.
    return fft_and_free(ff, one, wM, wN, wP);
}

static void dw_set_omp_threads(const dw_opts *s)
{
#ifdef _OPENMP
#ifdef MKL
    mkl_set_num_threads(s->nThreads_FFT);
    fprintf(s->log, "Set the number of MKL threads to %d\n", s->nThreads_FFT);
#else
    omp_set_num_threads(s->nThreads_OMP);
    fprintf(s->log, "Set the number of OMP threads to %d\n", s->nThreads_OMP);
    /* Fastest of static, dynamic and guided in limited tests */
    omp_set_dynamic(false);
    omp_set_schedule(omp_sched_static, 0);
    fprintf(s->log, "Using static scheduling for OMP\n");
    /* Better on heavily loaded machine? */
    //omp_set_schedule(omp_sched_guided, 0);
#endif
#endif
    return;
}

static float * acquire_psf(dw_opts *s, i64 * pM, i64 * pN, i64 *pP)
{
    if(s->input_psf != NULL)
    {
        *pM = s->input_psf_size.M;
        *pN = s->input_psf_size.N;
        *pP = s->input_psf_size.P;
        i64 sz = *pM * *pN * *pP * sizeof(f32);
        f32 * psf = fim_malloc(sz);
        memcpy(psf, s->input_psf, sz);
        return psf;
    }

    f32 * psf = fim_imread(s->psfFile, NULL, pM, pN, pP, s->verbosity);
    if(psf == NULL)
    {
        fprintf(stderr, "Failed to open %s\n", s->psfFile);
        return NULL;
    }
    return psf;
}

static float *prepare_psf(dw_opts *s,i64 M,i64 N,i64 P,i64 *pm,i64 *pn,i64 *pp)
{
    int64_t pM = 0, pN = 0, pP = 0;
    float * psf = NULL;

    if(s->verbosity > 0)
    {
        printf("Reading %s\n", s->psfFile);
    }

    psf = acquire_psf(s, &pM, &pN, &pP);
    if(!psf) exit(EXIT_FAILURE);

    if(s->verbosity > 4)
    {
        if(pM > 9)
        {
            printf("image data: ");
            for(size_t kk = 0; kk<10; kk++)
            {
                printf("%f ", psf[kk]);
            }
            printf("\n");
        }
    }

    if(fim_maxAtOrigo(psf, pM, pN, pP) == 0)
    {
        /* It might still be centered between pixels */
        if(s->verbosity > 0)
        {
            dw_print_warning(stdout);
            printf("The PSF is not centered!\n");
        }
        fprintf(s->log, " ! The PSF is not centered\n");
    }

    // Possibly the PSF will be cropped even more per tile later on

    fim_normalize_sum1(psf, pM, pN, pP);
    if(1)
    {
        psf = psf_autocrop(psf, &pM, &pN, &pP,
                           M, N, P, s);
    }
    *pm=pM; *pn=pN; *pp=pP;
    return psf;
}

#ifdef DW_CUDA
static i64 expanded_dim(i64 m,i64 k,int bq)
{
    if(bq==0) return m>k ? m : k;
    return m+(bq==1 ? (k+1)/2 : k-1);
}

static int cuda_layout(dw_opts *s,i64 M,i64 N,i64 P,float *psf,
                       i64 pM,i64 pN,i64 pP)
{
    const size_t mib=1024*1024,available=gpu_free_bytes();
    // A free-memory query is not a reservation. Leave headroom for driver
    // allocations and other applications between planning and execution.
    size_t budget=dw_cuda_budget(available);
    int bq=s->borderQuality;
    fprintf(s->log,"CUDA free %zu MiB, budget %zu MiB (7%% reserved)\n",
            available/mib,budget/mib);
    if(s->tiling_padding<0 || M>INT32_MAX || N>INT32_MAX){
        fprintf(stderr,"CUDA: invalid padding or image size\n");
        exit(EXIT_FAILURE);
    }
    // Enumerate candidate divisions of the long axis. Check actual edge and
    // interior dimensions, since smaller FFTs can require more workspace.
    const i64 longest=M>N ? M : N;
    const int joint=s->cuda_fft_auto && bq>0;
    if(joint) s->cuda_layout_budget=budget;
    for(i64 parts=1;parts<=longest;parts++){
        i64 side=(longest+parts-1)/parts;
        if(parts>1 && (side<32 || side<=s->tiling_padding)) break;
        if(parts>1 && (s->flatfieldFile || s->psigma>0 || s->refFile ||
           s->iterdump || s->fulldump || s->input_image || !s->imFile ||
           !s->outFile || s->write_result_to_buffer || s->lookahead>0 ||
           s->zcrop>0 || s->auto_zcrop>0)){
            fprintf(stderr,"CUDA: whole volume exceeds budget and requested options require untiled processing.\n");
            exit(EXIT_FAILURE);
        }
        if(((M+side-1)/side)*((N+side-1)/side)>65536) break;
        tiling *layout=tiling_create(M,N,P,side,s->tiling_padding);
        dw_tile_plan plan={M,N,P,(int)side,s->tiling_padding,layout->nTiles,budget};
        for(int t=0;t<layout->nTiles;t++){
            i64 m=layout->tiles[t]->xsize[0], n=layout->tiles[t]->xsize[1];
            if(gpu_tile_repeat(&plan,m,n)) continue;
            i64 u=pM,v=pN,w=pP;
            if(parts>1 && !fits_global_psf(m,n,P,u,v,w,bq)){
                dw_opts quiet=*s;
                quiet.verbosity=0;
                float *copy=fim_copy(psf,u*v*w);
                fim_normalize_sum1(copy,u,v,w);
                copy=psf_autocrop(copy,&u,&v,&w,m,n,P,&quiet);
                fim_free(copy);
            }
            i64 a=expanded_dim(m,u,bq),b=expanded_dim(n,v,bq),c=expanded_dim(P,w,bq);
            double ms=0;
            // Check every candidate's actual cuFFT scratch, not just the
            // minimum grid: a padded plan can require less temporary space.
            const char *mode=getenv("DW_CUDA_PSF_SPECTRUM");
            if(mode && *mode && strcmp(mode,"auto") && strcmp(mode,"dense") && strcmp(mode,"packed")){
                fprintf(stderr,"DW_CUDA_PSF_SPECTRUM must be auto, dense or packed\n");
                exit(EXIT_FAILURE);
            }
            // A measured plan depends on the actual normalized optics, not
            // just a shape. Never reuse it for another tile or a host PSF.
            int eligible=parts==1 && bq>0 && !s->fulldump &&
                !getenv("DW_DISABLE_CUDA_PSF") && !getenv("DW_DISABLE_PSF_CACHE") &&
                !getenv("DW_DISABLE_TILE_CACHE") && !getenv("DW_DISABLE_WEIGHT_CACHE") &&
                (!mode || strcmp(mode,"dense"));
            int force=eligible && mode && !strcmp(mode,"packed");
            size_t need=SIZE_MAX;
            if(!force) need=joint ? gpu_choose_grid(&s->cuda_choices,&s->cuda_plans,
                               m,n,P,&a,&b,&c,bq,budget,&ms,s->log,NULL)
                              : gpu_fixed_grid(NULL,m,n,P,a,b,c,bq>0,budget,NULL);
            if(eligible && need>budget){
                float *copy=fim_copy(psf,u*v*w);
                fim_normalize_sum1(copy,u,v,w);
                dw_psf_key optics={copy,u,v,w};
                need=gpu_try_spectrum(&s->cuda_plans,m,n,P,a,b,c,bq,joint,optics,budget,&ms,s->log);
                // Use these exact normalized bytes, not a second parallel
                // reduction in a possibly different floating-point order.
                if(need<=budget) memcpy(psf,copy,sizeof(float)*u*v*w);
                fim_free(copy);
                if(force && need>budget){
                    fprintf(s->log,"CUDA packed spectrum unavailable; retrying ordinary layout\n");
                    need=joint ? gpu_choose_grid(&s->cuda_choices,&s->cuda_plans,
                                m,n,P,&a,&b,&c,bq,budget,&ms,s->log,NULL)
                               : gpu_fixed_grid(NULL,m,n,P,a,b,c,1,budget,NULL);
                }
            }
            gpu_tile_measure(&plan,m,n,need,ms);
            if(plan.peak>budget) break;
        }
        int tiles=layout->nTiles;
        tiling_free(layout);
        free(layout);
        if(!gpu_tiles_fit(&plan)){
            fprintf(s->log,"CUDA rejected %d tile(s): over budget or unsupported FFT\n",tiles);
            continue;
        }
        // Increasing divisions cannot decrease tile count. Stop at the
        // first fit: FFT pair time ignores seams, overlap and host I/O.
        const int timed=!plan.untimed;
        const double score=timed?plan.score:0;
        const size_t peak=plan.peak;
        if(joint) fprintf(s->log,"CUDA joint trial: %d tile(s), %zu MiB peak, %.4f ms FFT/update%s\n",
                          tiles,(peak+mib-1)/mib,2*score,timed?"":" (untimed fallback)");
        char msg[256];
        snprintf(msg,sizeof msg,"CUDA auto: %zu MiB free, %zu MiB budget, %zu MiB estimated peak; %d tile(s), max side %d, padding %d\n",
                 available/mib,budget/mib,(peak+mib-1)/mib,tiles,(int)side,
                 tiles==1 ? 0 : s->tiling_padding);
        fprintf(s->log,"%s",msg);
        if(s->verbosity>0) fprintf(stderr,"%s",msg);
        fflush(s->log);
        return tiles==1 ? 0 : (int)side;
    }
    fprintf(stderr,"CUDA: no safe XY layout found with %zu MiB free. Free GPU memory or use --method shb.\n",available/mib);
    exit(EXIT_FAILURE);
}
#endif

int dw_run(dw_opts * s)
{
    struct timespec tstart, tend;
    dw_gettime(&tstart);
    // Resolve after backend selection so CPU/OpenCL keep their defaults.
    int original_padding=s->tiling_padding;
    if(s->method==DW_METHOD_SHBCUDA && !s->tilepad_set && s->tiling_padding==20)
        s->tiling_padding=192;
    dcw_init_log(s);
    struct timespec profile_stamp;
    if(s->cuda_profile && s->method!=DW_METHOD_SHBCUDA)
        fprintf(s->log,"CUDA profile skipped: non-CUDA backend\n");
    if(s->cuda_latest){
        if(s->method!=DW_METHOD_SHBCUDA && !s->auto_gpu){
            fprintf(stderr,"--cuda-latest requires --method shbcuda or --gpu\n");
            exit(EXIT_FAILURE);
        }
        fprintf(s->log,"SHB output: latest completed update\n");
    }

    if(s->verbosity > 1)
    {
        dw_opts_fprint(NULL, s);
        printf("\n");
    }

    s->verbosity > 1 ? dw_fprint_info(NULL, s) : 0;
    dw_set_omp_threads(s);

    ftif_t * ftif = fim_tiff_new(stdout, s->verbosity);

    int64_t M = 0, N = 0, P = 0;
    if(s->imFile != NULL)
    {
        if(fim_imread_size(s->imFile, &M, &N, &P))
        {
            printf("fim_imread_size failed to open %s\n", s->imFile);
            s->tiling_padding=original_padding;
            return -1;
        } else {
            if(s->verbosity > 3)
            {
                printf("Got image info from %s\n", s->imFile);
            }
        }
    } else {
        M = s->input_image_size.M;
        N = s->input_image_size.N;
        P = s->input_image_size.P;
    }

    if(s->verbosity > 1)
    {
        printf("Image dimensions: %" PRId64 " x %" PRId64 " x %" PRId64 "\n",
               M, N, P);
    }


    i64 pM=0,pN=0,pP=0;
    float *psf=NULL;
    int tiling = 0;
#ifdef DW_CUDA
    // A negative limit means automatic; zero explicitly requests an untiled job.
    // A zero-iteration copy needs no GPU and must work without a CUDA context.
    const int automatic=s->method==DW_METHOD_SHBCUDA && s->tiling_maxSize<0 && s->nIter!=0;
    int original_limit=s->tiling_maxSize;
    // Record the source extent before automatic layout search or manual tiling.
    if(s->method==DW_METHOD_SHBCUDA && s->cuda_fft_auto && s->borderQuality>0 && s->nIter!=0)
        gpu_fft_image(&s->cuda_choices,M,N,P,s->tiling_padding);
    if(automatic && s->zcrop<=0 && s->auto_zcrop<=0){
        psf=prepare_psf(s,M,N,P,&pM,&pN,&pP);
        profile_host(s,&profile_stamp,NULL);
        s->tiling_maxSize=cuda_layout(s,M,N,P,psf,pM,pN,pP);
        profile_host(s,&profile_stamp,"layout");
    }
#endif
    if(s->tiling_maxSize > 0 && (M > s->tiling_maxSize || N > s->tiling_maxSize))
    {
        tiling = 1;
    }

    float * im = NULL;
    ttags * T = ttags_new();

    if(tiling == 0)
    {
        if(s->imFile != NULL)
        {
            if(s->verbosity > 0 )
            {
                printf("Reading %s\n", s->imFile);
            }

            profile_host(s,&profile_stamp,NULL);
            im = fim_imread(s->imFile, T, &M, &N, &P, s->verbosity);
            profile_host(s,&profile_stamp,"input");
            if(im == NULL)
            {
                fprintf(stderr, "Failed to open %s\n", s->imFile);
                exit(EXIT_FAILURE);
            }

            if(s->verbosity > 4)
            {
                if(M > 9)
                {
                    printf("image data: ");
                    for(size_t kk = 0; kk<10; kk++)
                    {
                        printf("%f ", im[kk]);
                    }
                    printf("\n");
                }
                printf("Done reading\n"); fflush(stdout);
            }
        }

        if(s->input_image != NULL)
        {
            im = fim_malloc(M*N*P*sizeof(float));
            memcpy(im, s->input_image, M*N*P*sizeof(float));
        }

        if(s->auto_zcrop > 0)
        {
            if(s->verbosity > 0)
            {
                printf("Cropping the image to %" PRId64 " x %" PRId64 " x %d\n",
                       M, N, s->auto_zcrop);
            }
            float * zim = fim_auto_zcrop(im, M, N, P, s->auto_zcrop);
            if(zim == NULL)
            {
                fprintf(stderr,
                        "Automatic cropping failed\n");
                exit(EXIT_FAILURE);
            }
            fim_free(im);
            im = zim;
            P = s->auto_zcrop;

        }

        if(s->zcrop > 0)
        {
            if(2*s->zcrop > P)
            {
                fprintf(stderr, "Impossible to remove 2x%d planes from an image with %zu planes\n",
                        s->zcrop, P);
            }
            if(s->verbosity > 0)
            {
                printf("Removing %d planes from the top and bottom of the image\n",
                       s->zcrop);
            }
            float * zim = fim_zcrop(im, M, N, P, (size_t )s->zcrop);
            if(zim == NULL)
            {
                fprintf(stderr,
                        "Automatic cropping failed\n");
                exit(EXIT_FAILURE);
            }
            fim_free(im);
            im = zim;
            P = P - 2*s->zcrop;
            if(s->verbosity > 0)
            {
                printf("New image size: [%" PRId64 "x %" PRId64 "x %" PRId64 "]\n",
                       M, N, P);
            }
        }


        if(fim_min(im, M*N*P) < 0)
        {
            fprintf(stderr,
                    "ERROR: The image contains negative values, can not continue!\n");
            fprintf(s->log,
                    "ERROR: The image contains negative values, can not continue!\n");
            exit(EXIT_FAILURE);
        }
        float maxval = fim_max(im, M*N*P);
        if(maxval < 1.0)
        {
            fprintf(stderr,
                    "ERROR: The image has too low intensity, can not continue!\n");
            fprintf(s->log,
                    "ERROR: The image has too low intensity, can not continue!\n");
            fprintf(s->log, "The largest value of the input image is %f\n",
                    maxval);
            exit(EXIT_FAILURE);
        }

        if(maxval < 100)
        {
            if(s->verbosity > 0)
            {
                printf("WARNING: The largest value of the input image is %f\n",
                       maxval);
            }
            fprintf(s->log,
                    "WARNING: The largest value of the input image is %f\n",
                    maxval);
        }


        if(s->refFile != NULL)
        {
            int64_t rM = 0, rN = 0, rP = 0;
            s->ref = fim_imread(s->refFile, NULL, &rM, &rN, &rP, s->verbosity);
            if(s->ref == NULL)
            {
                fprintf(stderr, "Failed to open %s\n", s->imFile);
                exit(1);
            }
            if( (rM != M) || (rN != N) || (rP != P) )
            {
                fprintf(stderr, "Image and reference image does not have matching size\n");
                exit(1);
            }
        }

    }

    // Set up the string for the TIFFTAG_SOFTWARE
    char * swstring = malloc(1024);
    assert(swstring != NULL);
    sprintf(swstring, "deconwolf %s", deconwolf_version);
    ttags_set_software(ftif, T, swstring);
    free(swstring);

    // fim_tiff_write("identity.tif", im, M, N, P);

    if(!psf) psf=prepare_psf(s,M,N,P,&pM,&pN,&pP);
#ifdef DW_CUDA
    if(automatic && (s->zcrop>0 || s->auto_zcrop>0))
    {
        profile_host(s,&profile_stamp,NULL);
        cuda_layout(s,M,N,P,psf,pM,pN,pP);
        profile_host(s,&profile_stamp,"layout");
    }
#endif


    if(s->verbosity > 0)
    {
        printf("Output: %s(.log.txt)\n", s->outFile);
    }

    float * out = NULL;

    if(tiling)
    {
        if(s->flatfieldFile != NULL)
        {
            dw_print_warning(stdout);
            printf("Flat-field correction can't be used in tiled mode\n");
        }
        if(s->method==DW_METHOD_SHBCUDA && s->nIter!=0){
            // Match untiled normalization exactly, once after the global crop.
            fim_normalize_sum1(psf,pM,pN,pP);
            fprintf(s->log,"CUDA global PSF: %" PRId64 "x%" PRId64 "x%" PRId64 "\n",pM,pN,pP);
        }
        deconvolve_tiles(M, N, P,
                         psf, pM, pN, pP, // psf and size
                         s);// settings
        fim_free(psf);
    } else {
#ifdef DW_CUDA
        if(!automatic || !gpu_has_spectrum(s->cuda_plans))
#endif
            fim_normalize_sum1(psf, pM, pN, pP);
        if(s->flatfieldFile != NULL)
        {
            flatfieldCorrection(s, im, M, N, P);
        }

        /* Pre filter by psigma */
        prefilter(s, im, M, N, P, psf, pM, pN, pP);

        if(s->offset > 0)
        {
            fim_add_scalar(im, M*N*P, s->offset);
        }

        /* Note: psf is freed bu the deconvolve_* functions*/
        out = s->fun(im, M, N, P, // input image and size
                     psf, pM, pN, pP, // psf and size
                     s);// settings

        if(s->offset > 0)
        {
            fim_add_scalar(im, M*N*P, -s->offset);
            fim_project_positive(im, M*N*P);
        }

        psf = NULL;
    }

    if(tiling == 0)
    {
        fim_free(im);


        if(out == NULL)
        {
            if(s->verbosity > 0)
            {
                printf("Nothing to write to disk :(\n");
            }
        }

        if(out != NULL && s->outFile != NULL)
        {
            profile_host(s,&profile_stamp,NULL);
            double nZeros = get_nbg(out, M*N*P, s->bg);
            fprintf(s->log, "%f%% pixels at bg level in the output image.\n", 100*nZeros/(M*N*P));
            if(s->verbosity > 1)
            {
                printf("%f%% pixels at bg level in the output image.\n", 100*nZeros/(M*N*P));
                printf("Writing to %s\n", s->outFile); fflush(stdout);
                printf("Outformat: %d\n", s->outFormat);
            }


            if(s->outFormat == 32)
            {
                if(s->iterdump)
                {
                    char * outFile = gen_iterdump_name(s, s->nIter);
                    fim_imwrite_f32(outFile, out, T, M, N, P);
                    free(outFile);
                } else {
                    fim_imwrite_f32(s->outFile, out, T, M, N, P);
                }
            } else {
                if(s->iterdump)
                {
                    char * outFile = gen_iterdump_name(s, s->nIter);
                    float scaling = scaling_for_u16(out, M*N*P);
                    fim_imwrite_u16(outFile, out, T, M, N, P, scaling);
                    free(outFile);
                } else {
                    if(s->scaling <= 0)
                    {
                        s->scaling = scaling_for_u16(out, M*N*P);
                    }
                    fprintf(s->log, "scaling: %f\n", s->scaling);
                    fim_imwrite_u16(s->outFile, out, T, M, N, P, s->scaling);
                }
            }
            profile_host(s,&profile_stamp,"output");
        }

        if(s->write_result_to_buffer == 1 && out != NULL)
        {
            s->result = malloc(M*N*P*sizeof(float));
            memcpy(s->result, out, M*N*P*sizeof(float));
            s->result_size.M = M;
            s->result_size.N = N;
            s->result_size.P = P;
        }

    }

    ttags_free(&T);

    s->tiling_padding=original_padding;
#ifdef OPENCL
    clu_clear(&s->cl_plan);
#endif
#ifdef DW_CUDA
    s->tiling_maxSize=original_limit;
    s->cuda_layout_budget=0;
    gpu_release_plans(&s->cuda_plans);
#endif
    if(s->verbosity > 1)
    {
        printf("Finalizing "); fflush(stdout);
    }

    fim_free(out);


    dw_gettime(&tend);
    fprintf(s->log, "Took: %f s\n", timespec_diff(&tend, &tstart));
    dcw_close_log(s);

    if(s->verbosity > 1)
    { fprint_peak_memory(stdout); }

    if(s->verbosity > 0)
    {
        printf("Done!\n");
    }
    fim_tiff_destroy(ftif);
    return EXIT_SUCCESS;
}

int dw_deconvolve_cli(int argc, char ** argv)
{
    dw_opts * s = dw_opts_new(); /* Load default settings and initialize */
    dw_argparsing(argc, argv, s); /* Parse command line */

    dw_init_status dw_stat = dw_opts_validate_and_init(s);
    switch(dw_stat)
    {
    case dw_ok:
        break;
    case dw_warning:
        dw_opts_free(&s);
        return EXIT_SUCCESS;
        break;
    case dw_error:
        dw_opts_free(&s);
        return EXIT_FAILURE;
        break;
    }


    int ret = dw_run(s); /* And do the job */
    dw_opts_free(&s);
    return ret;
}
