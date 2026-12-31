# Evaluation protocol

[Project overview](../README.md) · [Reproduction guide](reproduce.md)

## What we evaluated

We ran RT-Splatting on two scenes and trained standard 3D Gaussian Splatting (3DGS) on the Tongji scene for comparison. The file prefixes below identify the corresponding records in [metrics/](../metrics/). The resolution column gives the value of the training script’s `-r` argument.

| File prefix | Scene | Method | Resolution | Training steps | Test set |
|---|---|---|---:|---:|---|
| `van` | Van, 238 views from the authors | RT-Splatting | 4 | 61,000 | 30 views, 29 nonempty masks |
| `showcase_rt` | Tongji display case, 200 views | RT-Splatting | 2 | 61,000 | 25 views, 25 nonempty masks |
| `showcase_3dgs` | Same display case and cameras | Standard 3DGS | 2 | 30,000 | Same 25 views and masks |

Each run has a `*_results.json` summary and a `*_per_view.json` file. Both retain the original metric names and numerical values. Run `python scripts/report.py` from the repository root to recompute the means from the saved scores. Computing the metrics from pixels requires the rendered images, reference photographs, evaluation masks, and [the authors’ evaluation script](https://github.com/sjj118/RT-Splatting/blob/3f45b3cac4be04db9f3092234666b695991b268a/metrics.py).

## How we compared the display-case renders

We sorted the 200 images by filename and held out every eighth view, starting with the first. Both models used the remaining 175 views for training. The baseline script checks the camera order and verifies that the two runs have identical reference images before copying the RT-Splatting evaluation masks to the baseline run.

### What masked PSNR measures

The evaluator applies the same binary glass mask to the render and its reference photo. It sets all pixels outside the mask to zero in both images, then computes metrics over the entire masked image. Those zeroed pixels still count toward the denominator of the mean squared error used for peak signal-to-noise ratio (PSNR).

For a fair comparison of the scores, keep the view, image size, and mask fixed. A smaller mask leaves more matching black pixels. This is why we compare masked scores **across methods for the same view** and report full-image scores separately.

### How we calculated the gain

For each held-out view, we subtracted the baseline’s masked PSNR from RT-Splatting’s masked PSNR. All 25 differences were positive. Their mean was **1.8051 dB**, which rounds to **1.81 dB**. We used the original per-view values before rounding.

| Test image | 3DGS | RT-Splatting | Gain | Reason for inclusion |
|---|---:|---:|---:|---|
| `00011.png` | 27.43 dB | 32.36 dB | +4.93 dB | Largest gain |
| `00018.png` | 34.56 dB | 36.10 dB | +1.54 dB | Median gain |

The [README](../README.md) shows matching crops from these views. We computed the scores before cropping.

### What the results support

The display-case comparison covers two complete training configurations. RT-Splatting used masks during training and evaluation. Standard 3DGS used them only for evaluation. The runs also differed in training duration. Full-image SSIM was close, with a slight advantage for 3DGS (0.8945 versus 0.8939).

To assess gradient gating in isolation, we referred to the authors’ [paper](https://arxiv.org/abs/2605.18263). Figure 5 shows the windshield example, and Table 3 reports a gain of about **0.23 dB** in masked PSNR across Sedan and Truck when the authors enabled gating. This is the ablation shown on slide 7. The **1.8 dB** figure on slide 9 comes from our own display-case comparison. We evaluated Van separately as a single scene.

## Why Van has 29 masked scores

The mask for `00007.png` is empty in our Van test output. The pinned evaluator skips empty masks when computing scores but pairs the resulting list with the full sequence of filenames. As a result, some per-view masked scores may have the wrong filename.

We preserve the original JSON and average the 29 valid masked values. To inspect a particular Van view, recompute its score from the image pair and its nonempty mask. The full-image metrics cover all 30 views.

## Campus capture and reconstruction

We sampled three camera paths at different heights. The low, middle, and high passes yielded 71, 63, and 66 frames, respectively. COLMAP registered all 200 views and reconstructed 62,690 sparse points with a mean reprojection error of 0.909 pixels. The undistorted images and masks measured 1894 × 1065 pixels. The median mask covered 23.61% of the image.

We estimated the scene bounds using the training views only. In the original COLMAP coordinate system, the sphere center was approximately `(2.322842, -0.504018, 4.228027)`, its radius was `2.311792`, and the axis order was `0, 2, 1`. A new COLMAP reconstruction can change the coordinate system. Recompute these values from the new poses and masks before training.

## Interpreting the reflection slider

The viewer adjusts the saved composite using the reflection image and the predicted reflectance at each pixel. At 100% it shows the original render. At 0% the effects of attenuation and scattering remain, so the result can differ from the raw transmission image.

Our photographs show reflection and transmission together. We evaluated the final composite against those photos and inspected the individual layers visually. Independent measurements of layer accuracy would require separate reference images for reflection and transmission.
