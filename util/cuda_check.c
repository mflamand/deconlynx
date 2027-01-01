#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <tiffio.h>
#define CHECK(x) do { if(!(x)) {fprintf(stderr,"Failed: %s\n",#x);exit(1);} } while(0)
static double sq(double x){return x*x;}
static void generate(const char *path,int w,int h,int d,int psf)
{
    TIFF *f=TIFFOpen(path,"w");
    CHECK(f);
    float row[w];
    for(int z=0;z<d;z++){
        TIFFSetField(f,TIFFTAG_IMAGEWIDTH,w);
        TIFFSetField(f,TIFFTAG_IMAGELENGTH,h);
        TIFFSetField(f,TIFFTAG_BITSPERSAMPLE,32);
        TIFFSetField(f,TIFFTAG_SAMPLEFORMAT,SAMPLEFORMAT_IEEEFP);
        TIFFSetField(f,TIFFTAG_SAMPLESPERPIXEL,1);
        TIFFSetField(f,TIFFTAG_PHOTOMETRIC,PHOTOMETRIC_MINISBLACK);
        TIFFSetField(f,TIFFTAG_PLANARCONFIG,PLANARCONFIG_CONTIG);
        for(int y=0;y<h;y++){
            for(int x=0;x<w;x++){
                double a=x-w/2,b=y-h/2,c=z-d/2;
                row[x]=psf>0 ? exp(-.3*sq(a)-.4*sq(b)-.21*sq(c))*(1+.03*a)
                    : 8+500*exp(-.13*sq(a)-.16*sq(b)-.08*sq(c))
                       +170*exp(-.28*sq(x-1)-.25*sq(y-4)-.2*sq(z-1))
                       +((x*31+y*17+z*11)%7);
                // Only the last tile sees this minimum. A first-tile or
                // first-plane estimate cannot match the whole-image result.
                if(psf<0 && x==w-1 && y==h-1 && z==d-1) row[x]=0.f;
                if(psf==-2) row[x]=10.f; // Analytic whole-volume flat start.
                // Equal maxima in separate CUDA blocks exercise the first-index
                // tie break. Neither peak lies at the geometric centre.
                if(psf==2 && ((x==3 && y==2 && z==2) ||
                              (x==7 && y==6 && z==5))) row[x]=2.f;
            }
            CHECK(TIFFWriteScanline(f,row,y,0)==1);
        }
        CHECK(TIFFWriteDirectory(f));
    }
    TIFFClose(f);
}
int main(int argc,char **argv)
{
    if(argc==1){
        // An odd width exercises unequal tile sizes. The asymmetric PSF and
        // off-center feature make a mistaken adjoint or boundary shift visible.
        generate("image.tif",65,52,13,0);
        generate("varying.tif",65,52,13,-1);
        generate("constant.tif",65,52,13,-2);
        generate("psf.tif",11,9,7,1);
        generate("tied.tif",11,9,7,2);
        // Long interior rows compress even when tiny edge-heavy tiles do
        // not. The non-aligned width also exercises the last partial group.
        generate("wide.tif",2049,21,13,0);
        return 0;
    }
    CHECK(argc==3);
    TIFF *f[2]={TIFFOpen(argv[1],"r"),TIFFOpen(argv[2],"r")};
    double diff=0,norm=0;
    float row[2][65];
    for(int z=0;z<13;z++){
        for(int k=0;k<2;k++){
            uint32_t w,h;
            uint16_t fmt;
            CHECK(f[k] && TIFFSetDirectory(f[k],z));
            CHECK(TIFFGetField(f[k],TIFFTAG_IMAGEWIDTH,&w) && w==65);
            CHECK(TIFFGetField(f[k],TIFFTAG_IMAGELENGTH,&h) && h==52);
            CHECK(TIFFGetField(f[k],TIFFTAG_SAMPLEFORMAT,&fmt) && fmt==SAMPLEFORMAT_IEEEFP);
            CHECK(TIFFScanlineSize(f[k])==sizeof(row[k]));
        }
        for(int y=0;y<52;y++){
            for(int k=0;k<2;k++) CHECK(TIFFReadScanline(f[k],row[k],y,0)==1);
            for(int x=0;x<65;x++){
                diff+=sq(row[0][x]-row[1][x]);
                norm+=sq(row[0][x]);
            }
        }
    }
    for(int k=0;k<2;k++){
        CHECK(TIFFNumberOfDirectories(f[k])==13);
        TIFFClose(f[k]);
    }
    printf("relative L2: %.8g\n",sqrt(diff/norm));
    CHECK(norm>0 && sqrt(diff/norm)<1e-4);
}
