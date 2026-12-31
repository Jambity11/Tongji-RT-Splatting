# Reproducing RT-Splatting on a Glass Display Case

<p align="center">
  <strong>Computer Graphics · Software Engineering · Tongji University · Fall 2026</strong><br>
  <a href="https://arxiv.org/abs/2605.18263">Paper (CVPR 2026 Highlight)</a> ·
  <a href="https://sjj118.github.io/RT-Splatting/">Authors’ project page</a> ·
  <a href="https://github.com/sjj118/RT-Splatting/tree/3f45b3cac4be04db9f3092234666b695991b268a">Original implementation</a> ·
  <a href="docs/reproduce.md">Reproduction guide</a> ·
  <a href="docs/experiments.md">Evaluation protocol</a>
</p>

**Can a model reproduce a moving reflection on glass while keeping the fan behind it clearly visible?** We first trained RT-Splatting on the authors’ Van scene. We then filmed a glass display case at Tongji University from three heights and compared RT-Splatting with standard 3D Gaussian Splatting (3DGS) on 25 held-out views.

<p align="center">
  <img src="assets/showcase.gif" width="832" alt="A virtual camera moves around the display case. The composite appears on the left, with reflection above transmission on the right.">
</p>

The large panel shows a novel view rendered by RT-Splatting. In the upper right, a bright patch moves across the glass lid as the camera rises. In the lower right, the panda on the fan remains visible through the glass. Both layers are model estimates. The clip plays at twice the original speed.

## What changes on the glass?

Each row shows the same crop from a held-out photograph and the two corresponding renders. Click any image to see the crop at its original resolution. The scores come from the full masked images.

### View 11 · Largest gain

A dark reflection covers part of the lid in the photograph. Standard 3DGS renders that area in light gray. RT-Splatting recovers the dark patch, though its edges are softer than in the photograph.

| Reference photo | Standard 3DGS | RT-Splatting |
|:---:|:---:|:---:|
| [![Dark reflection on the lid in the reference photo](assets/00011-gt.png)](assets/00011-gt.png) | [![Light gray lid rendered by 3DGS](assets/00011-3dgs.png)](assets/00011-3dgs.png) | [![Dark patch recovered by RT-Splatting](assets/00011-rt.png)](assets/00011-rt.png) |
| Masked PSNR ↑ | 27.43 dB | **32.36 dB** |

### View 18 · Median gain

From above, both models preserve the pattern on the fan. The differences are subtler along the top edge of the case and in the background stripes visible through the glass.

| Reference photo | Standard 3DGS | RT-Splatting |
|:---:|:---:|:---:|
| [![Photograph of the fan through the glass lid](assets/00018-gt.png)](assets/00018-gt.png) | [![Overhead view rendered by 3DGS](assets/00018-3dgs.png)](assets/00018-3dgs.png) | [![Overhead view rendered by RT-Splatting](assets/00018-rt.png)](assets/00018-rt.png) |
| Masked PSNR ↑ | 34.56 dB | **36.10 dB** |

## Results across all 25 test views

RT-Splatting achieved higher masked PSNR on **all 25 views** of the display case, with a mean gain of **1.81 dB** over standard 3DGS. Each bar shows the gain for one view. The dashed line marks the mean, and the green bars identify the two examples above.

![Masked PSNR gains range from 0.28 to 4.93 dB. View 11 has the largest gain and view 18 has the median gain.](assets/gains.svg)

| Scene and method | Training steps | Test views | Full-image PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | Masked PSNR ↑ (dB) |
|---|---:|---:|---:|---:|---:|---:|
| Tongji display case · 3DGS | 30,000 | 25 | 27.78 | **0.8945** | 0.1193 | 32.14 |
| Tongji display case · RT-Splatting | 61,000 | 25 | **28.24** | 0.8939 | **0.1123** | **33.94** |
| Van · RT-Splatting | 61,000 | 30 | 23.68 | 0.7770 | 0.2298 | 31.76 |

Standard 3DGS scored slightly higher on full-image SSIM. Both display-case runs used the same camera poses, test split, and evaluation masks. RT-Splatting also used glass masks during training and ran for more steps, so the comparison measures the combined effect of these choices. The Van result covers 30 full images and 29 nonempty masks. See the [evaluation protocol](docs/experiments.md) for details.

## Verify the results

With Git and Python 3.10 or later, you can check the published averages using only the Python standard library. The script reads the per-view scores in [metrics/](metrics/) and compares their means with the saved summaries.

~~~bash
git clone https://github.com/Jambity11/Tongji-RT-Splatting.git
cd Tongji-RT-Splatting
python scripts/report.py
~~~

The final line reports the paired comparison.

~~~text
Masked PSNR: 25/25 improved, mean +1.8051 dB, largest +4.93 dB (00011.png)
~~~

## Run the experiments

| Task | Requirements | Instructions |
|---|---|---|
| Regenerate the chart | Python standard library | `python scripts/figures.py` |
| Train on Van | Linux, an NVIDIA GPU, and the authors’ dataset | [Set up the environment](docs/reproduce.md#1-environment) and [train on Van](docs/reproduce.md#2-van) |
| Reproduce the campus comparison | Linux GPU and the original recordings or prepared scene | [Tongji display case](docs/reproduce.md#3-tongji-display-case) and [3DGS baseline](docs/reproduce.md#4-3dgs-baseline) |
| Explore the layers or render a camera path | Test renders for the viewer, trained model for the flythrough | [Visualization](docs/reproduce.md#5-visualization) |

**Data availability.** The authors provide the Van dataset separately. We keep the campus recordings, full scene, and trained models locally. Repeating the campus training run requires the recordings or the prepared scene. The public repository includes the evaluation records for both scenes, example crops, and code for the full workflow.

## Repository layout

- [scripts/](scripts/) contains the setup, reconstruction, segmentation, training, evaluation, and visualization scripts.
- [metrics/](metrics/) contains per-view scores and summaries for all three runs.
- [docs/](docs/) explains how to reproduce the experiments and interpret the metrics.
- [assets/](assets/) contains the animation, chart, and crops on this page. See [how to regenerate the figures](docs/reproduce.md#6-readme-figures).

The scripts place dependencies and new runs in `work/`. The team keeps its original recordings, training backups, and offline demos in `local/`. The [ignore rules](.gitignore) keep these directories, presentation files, and archives out of version control.

## References

This course project uses the original training and rendering implementations. The setup script downloads them at the revisions listed in the [reproduction guide](docs/reproduce.md). Each upstream project provides its own license and terms for using its code, data, and models.

1. Ji Shi et al. [*RT-Splatting: Joint Reflection-Transmission Modeling with Gaussian Splatting*](https://openaccess.thecvf.com/content/CVPR2026/papers/Shi_RT-Splatting_Joint_Reflection-Transmission_Modeling_with_Gaussian_Splatting_CVPR_2026_paper.pdf). CVPR 2026.
2. Bernhard Kerbl et al. [*3D Gaussian Splatting for Real-Time Radiance Field Rendering*](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/). SIGGRAPH 2023.
3. Johannes L. Schönberger and Jan-Michael Frahm. [*Structure-from-Motion Revisited*](https://openaccess.thecvf.com/content_cvpr_2016/papers/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.pdf). CVPR 2016.
4. Nikhila Ravi et al. [*SAM 2: Segment Anything in Images and Videos*](https://openreview.net/forum?id=Ha6RTeWMd0). ICLR 2025.
