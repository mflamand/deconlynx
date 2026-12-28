deconwolf[^1] is a software for 3-D deconvolution of fluorescent
wide-field images.

**Experimental CUDA fork (branch `cuda-wsl`).** See the
[CUDA build and validation guide](CUDA-WSL.md) for WSL2 and native Windows.
Use `--gpu` to try CUDA, then OpenCL, then CPU at runtime, or
`--method shbcuda` to require CUDA. The upstream releases
linked below do not include this branch's changes.

To get started, please see the [documentation](https://elgw.github.io/deconwolf/).

For Windows 11, Binaries/installers can be found at the [releases
page](https://github.com/elgw/deconwolf/releases).

A few showcases can be found at
[deconwolf.fht.org/](https://deconwolf.fht.org/).


[^1]: E. Wernersson et al. "Deconwolf enables high-performance
    deconvolution of widefield fluorescence microscopy images", in
    Nature Methods, 2024, [doi](https://doi.org/10.1038/s41592-024-02294-7)
