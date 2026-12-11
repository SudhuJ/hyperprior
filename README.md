# Rate Distortion Limits on Image Compression

A study of the gap between practical image codecs and rate–distortion theory.
It starts from classical transform coding written from scratch (DCT, CDF 9/7
wavelet, adaptive range coding) and ends with learned codecs (Ballé et al.'s
scale hyperprior and its successors). The central question is how much of that
gap comes from **the transform**, **the quantiser**, and **the entropy model
(side information vs. context)**.

## Status

**Step 1 is done:** classical codecs that write real, decodable bitstreams.

| Kodak, 0.1–2 bpp, PSNR RGB | BD-rate vs JPEG 4:2:0 | BD-PSNR |
|---|---:|---:|
| AVIF (libavif) | −53.2% | +3.69 dB |
| JPEG 2000 (OpenJPEG, 9/7, MCT) | −48.0% | +3.46 dB |
| WebP | −38.6% | +2.75 dB |
| **ours: CDF 9/7, 5 levels** | **−29.1%** | **+2.06 dB** |
| **ours: 8×8 DCT** | **−5.0%** | **+0.36 dB** |
| JPEG 4:2:0 | 0 | 0 |
| JPEG 4:4:4 | +15.9% | −0.80 dB |

![RD curves](results/rd_kodak_psnr.png)

Both of our codecs share everything except the transform: the same uniform
quantiser (no deadzone), the same coefficient coder, and no rate–distortion
optimisation. So **the 9/7 wavelet alone saves 22.9% BD-rate over the 8×8
DCT** here (measured directly between the two curves). JPEG 2000 saves another
22.5% over our wavelet coder, through what our baseline deliberately omits: a
deadzone quantiser, EBCOT's bit-plane context modelling, and RD-optimal
truncation. Later steps measure these one at a time.

## Roadmap

1. ✅ **Classical baseline.** YCbCr → 8×8 DCT or CDF 9/7 (lifting) → uniform
   quantiser → context-adaptive binary range coder. Rates come from real
   bitstream sizes, header included.
2. **Theoretical bound for classical coefficients.** Reverse water-filling over
   (gain-normalised) subbands gives the Gaussian R(D) for each image. Measure
   the codec's gap to it and check it against the high-rate
   uniform-quantiser penalty of ½·log₂(πe/6) ≈ 0.254 bit/sample (1.53 dB).
3. **Classical side information vs. context.** Forward-adaptive per-block
   variances sent as side info (a "hand-built hyperprior") against
   backward-adaptive neighbour contexts (no side info). Measure the side-info
   bits against the bits they save.
4. **Learned codecs.** Factorized prior, scale hyperprior (Ballé et al., ICLR
   2018), and mean-scale + context (Minnen et al., 2018), via CompressAI
   pretrained models.
5. **The oracle-variance question.** Wang et al. (arXiv 2601.09254) bound
   learned codecs using a per-latent "optimal variance" σ̂² = y². The decoder
   cannot know this, and the paper's rate does not charge for it. Make it
   transmittable (quantised side info) and measure how much of the claimed
   gap survives.
6. **Final evaluation.** Kodak RD curves (PSNR, MS-SSIM) and BD-rate for every
   method above against JPEG, JPEG 2000, WebP, AVIF and BPG.

## Layout

```
src/rdgap/
  color.py       BT.601 full-range RGB <-> YCbCr
  transforms.py  block DCT and CDF 9/7 (lifting), subband view, synthesis-gain normalisation
  entropy.py     LZMA-style binary range coder + context-modelled coefficient coder (numba)
  codec.py       bitstream format: encode(rgb, Config) -> bytes, decode(bytes) -> rgb
  metrics.py     PSNR, bpp, Bjontegaard BD-rate / BD-PSNR
scripts/
  get_kodak.py   download the 24 Kodak images to data/kodak/
  rd_sweep.py    run all codecs on Kodak -> results/rd_kodak.csv
  plot_rd.py     RD plot + BD-rate table -> results/
tests/           transforms, coder round-trips, bitstream == direct reconstruction, BD-rate
```

## Running

```bash
uv sync
uv run pytest
uv run python scripts/get_kodak.py
uv run python scripts/rd_sweep.py      # ~2 min on 8 cores
uv run python scripts/plot_rd.py
```

## Design notes

* **Gain-normalised subbands.** Each band is multiplied by the L2 norm of its
  synthesis basis function. With that normalisation, one step size gives each
  band the same per-coefficient MSE contribution, and the 9/7 behaves like an
  orthonormal transform for the bit-allocation analysis in step 2.
* **No tuning against the test set beyond one parameter.** The only tuned value
  is the chroma step multiplier, chosen on 6 images: 1.0 was within 0.5% of the
  best for RGB PSNR. A coarser chroma step hurts, because YCbCr → RGB amplifies
  chroma error.
* **Baseline gotcha.** Pillow's JPEG 2000 encoder defaults to `mct=0`, which
  codes R, G and B independently and costs ~4 dB on Kodak. The sweep passes
  `mct=1`.

## References

* J. Ballé, D. Minnen, S. Singh, S. J. Hwang, N. Johnston, *Variational image compression with a scale hyperprior*, ICLR 2018.
* D. Minnen, J. Ballé, G. Toderici, *Joint autoregressive and hierarchical priors for learned image compression*, NeurIPS 2018.
* C. Wang, Z. Liang, K. Niu, P. Zhang, *A Theoretical Framework for Rate-Distortion Limits in Learned Image Compression*, arXiv 2601.09254, 2026.
* R. C. Gonzalez, R. E. Woods, *Digital Image Processing*, 4th ed., §7 (wavelets), §8.9 (block transform coding), §8.11 (wavelet coding).
* T. M. Cover, J. A. Thomas, *Elements of Information Theory*, 2nd ed., §10.3 (reverse water-filling).
* G. Bjøntegaard, *Calculation of average PSNR differences between RD-curves*, VCEG-M33, 2001.
