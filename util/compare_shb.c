/* cc -O2 compare_shb.c -ltiff -lm -o compare_shb
 * Stream two float32 grayscale stacks; report differences without imposing
 * a scientific acceptance threshold on different FFT grids. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <tiffio.h>
#define REQUIRE(x) do { if(!(x)) { fprintf(stderr,"Invalid input: %s\n",#x); return 1; } } while(0)

int main(int argc,char **argv)
{
    REQUIRE(argc==3);
    TIFF *t[2]={TIFFOpen(argv[1],"r"),TIFFOpen(argv[2],"r")};
    REQUIRE(t[0] && t[1]);
    uint32_t w,h;
    REQUIRE(TIFFGetField(t[0],TIFFTAG_IMAGEWIDTH,&w) && w);
    REQUIRE(TIFFGetField(t[0],TIFFTAG_IMAGELENGTH,&h) && h);
    float *row[2]={calloc(w,sizeof(float)),calloc(w,sizeof(float))};
    REQUIRE(row[0] && row[1]);
    double norm=0,diff=0,peak=0;
    unsigned planes=0;
    for(;;) {
        for(int i=0;i<2;i++) {
            uint32_t x,y;
            uint16_t fmt,bits,channels;
            REQUIRE(TIFFGetField(t[i],TIFFTAG_IMAGEWIDTH,&x) && x==w);
            REQUIRE(TIFFGetField(t[i],TIFFTAG_IMAGELENGTH,&y) && y==h);
            REQUIRE(TIFFGetField(t[i],TIFFTAG_SAMPLEFORMAT,&fmt) && fmt==SAMPLEFORMAT_IEEEFP);
            REQUIRE(TIFFGetField(t[i],TIFFTAG_BITSPERSAMPLE,&bits) && bits==32);
            REQUIRE(TIFFGetFieldDefaulted(t[i],TIFFTAG_SAMPLESPERPIXEL,&channels) && channels==1);
            REQUIRE(TIFFScanlineSize(t[i])==(tmsize_t)(w*sizeof(float)));
        }
        for(uint32_t y=0;y<h;y++) {
            for(int i=0;i<2;i++) REQUIRE(TIFFReadScanline(t[i],row[i],y,0)==1);
            for(uint32_t x=0;x<w;x++) {
                double a=row[0][x],d=a-row[1][x];
                REQUIRE(isfinite(d));
                norm+=a*a;
                diff+=d*d;
                if(fabs(d)>peak) peak=fabs(d);
            }
        }
        planes++;
        int more=TIFFReadDirectory(t[0]);
        REQUIRE(more==TIFFReadDirectory(t[1]));
        if(!more) break;
    }
    for(int i=0;i<2;i++) { TIFFClose(t[i]); free(row[i]); }
    REQUIRE(norm>0);
    printf("%ux%ux%u relative_L2=%.9g max_abs=%.9g\n",w,h,planes,sqrt(diff/norm),peak);
    return 0;
}
