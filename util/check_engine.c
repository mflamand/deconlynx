#include "deconlynx.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

// Link without the CLI. Exercise repeated calls and borrowed-buffer lifetime.
int main(void)
{
    float image[32*32*9], original[32*32*9], kernel[5*5*5]={0};
    kernel[62]=2;
    for(int i=0;i<32*32*9;i++) image[i]=100+i%71;
    memcpy(original,image,sizeof image);
    dl_volume a={image,32,32,9}, b={kernel,5,5,5};
    float *out=NULL;
    if(!dl_reconstruct(a,b,-1,0,&out) || out) return 1;
    if(!dl_reconstruct(a,(dl_volume){kernel,0,5,5},2,0,&out) || out) return 5;
    image[0]=NAN;
    if(!dl_reconstruct(a,b,2,0,&out) || out) return 6;
    image[0]=original[0];
    for(int job=0;job<3;job++) {
        int n=job ? 2 : 0;
        if(dl_reconstruct(a,b,n,job==2,&out) || !out || out==image) return 2;
        if(memcmp(original,image,sizeof image) || kernel[62]!=2) return 3;
        for(int i=0;i<32*32*9;i++)
            if(!isfinite(out[i]) || out[i]<=0 || (!n && out[i]!=image[i]+5)) return 4;
        dl_free(out);
    }
    puts("Engine: invalid requests, zero, CPU, auto and input ownership OK");
    return 0;
}
