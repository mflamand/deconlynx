# DeconLynx credits

## Original Deconwolf software and method

Erik Wernersson and the [Deconwolf contributors](https://github.com/elgw/deconwolf)
developed the software on which this fork is based. DeconLynx inherits the
SHB deconvolution framework, CPU and OpenCL implementations, PSF tools
and image processing utilities. The upstream history also records contributions
by Benedikt Wimmer, Daniele Colombo, Julian Gurgo and Kilian Cavalotti.

For the scientific method, cite E. Wernersson et al.,
[Deconwolf enables high-performance deconvolution of widefield fluorescence microscopy images](https://doi.org/10.1038/s41592-024-02294-7),
Nature Methods (2024). Publication authorship and Git contributions are distinct.

## DeconLynx fork

The [independent fork](https://github.com/mflamand/deconwolf/tree/cuda-wsl)
branches from [Deconwolf revision 76c7bbe](https://github.com/elgw/deconwolf/commit/76c7bbe1d0713a9ed330740dd2052afd3b84741d).
Work on this branch adds CUDA/cuFFT execution for SHB, automatic backend
selection, GPU memory and FFT planning, resource reuse, regression tests
and native Windows and WSL2 build instructions.

For individual changes, consult the Git history. Early fork commits use
the local author label `Local Deconwolf`. The DeconLynx name does not
imply endorsement by the upstream authors or replace existing copyright
notices. See the [license](LICENSE).
