# Reproducing RT-Splatting

[Project overview](../README.md) · [Evaluation protocol](experiments.md)

Run the commands from the repository root. To check the reported numbers on Windows or Linux, run `python scripts/report.py` with Python 3.10 or later. This uses the metric files included in the repository.

For training, follow the Linux GPU instructions below. Start with [the environment](#1-environment), then choose [Van](#2-van) or the [Tongji display case](#3-tongji-display-case). The authors provide Van separately. The campus experiment requires our local recordings or the prepared scene.

## 1. Environment

We used one NVIDIA RTX 4090 with 24 GB of VRAM, Python 3.10, PyTorch 2.0.1+cu118, torchvision 0.15.2+cu118, and CUDA Toolkit 11.8. Choose a development image that includes `nvcc`. Install Git, curl, g++, FFmpeg, and conda. We recommend using the server’s local disk and a dedicated Python environment.

~~~bash
conda create -n tongji-rt python=3.10 -y
conda activate tongji-rt
nvidia-smi
nvcc --version
bash scripts/setup.sh rt
~~~

If your image already provides a compatible Python environment, activate it and start with the GPU and compiler checks. The setup script downloads RT-Splatting into `work/official`, compiles the CUDA extensions, and prepares the evaluation weights. Look for `Ready: rt` and the package list in `work/environment.txt`.

The [setup script](../scripts/setup.sh) pins the following components. Some Python dependencies follow upstream version ranges and may change between installations.

| Component | Version or revision |
|---|---|
| [RT-Splatting](https://github.com/sjj118/RT-Splatting) | `3f45b3cac4be04db9f3092234666b695991b268a` |
| [nvdiffrast](https://github.com/NVlabs/nvdiffrast) | 0.3.3 at `729261dc64c4241ea36efda84fbf532cc8b425b8` |
| [pycolmap](https://github.com/colmap/colmap) | 3.12.6 for sparse reconstruction on the CPU |
| [SAM 2](https://github.com/facebookresearch/sam2) | `2b90b9f5ceec907a1c18123530e92e794ad901a4` with SAM 2.1 Hiera Small |
| [Standard 3DGS](https://github.com/graphdeco-inria/gaussian-splatting) | `472689c0dc70417448fb451bf529ae532d32c095` |
| [Gaussian rasterizer](https://github.com/graphdeco-inria/diff-gaussian-rasterization) and [GLM](https://github.com/g-truc/glm) | `59f5f77` and `5c46b9c`, respectively. See the setup script for full revisions. |

## 2. Van

### Download the scene and train

~~~bash
bash scripts/setup.sh van
python scripts/run.py van --pilot --run
python scripts/run.py van --run
python scripts/report.py --van work/runs/van
~~~

The first command downloads the [authors’ scene archive](https://drive.google.com/drive/folders/1mmKcm1Fb5djX3B_PDKfC7XyfQ38_p5nl) (about 1.28 GB), checks its SHA-256 digest, and extracts the images, sparse reconstruction, and masks for Van. If the authors replace the archive, verify the dataset version before proceeding. On a server with limited network access, place the original archive at `work/cache/rt-splatting.zip` before running setup.

The pilot runs for 1,000 steps. The full run starts from scratch and trains for 61,000 steps. Both use the resolution, scene bounds, axis order, and initialization settings from the pinned version of the authors’ `eval.sh`.

- To preview commands, omit `--run` from a `scripts/run.py` invocation.
- Each run creates a new output directory and writes `run.log` there. For a repeat run, pass a fresh path such as `--output work/runs/van-v2` and use that path in subsequent commands.
- For long jobs, run the commands in a tmux session. Detach before disconnecting and keep the GPU instance running.

### Inspect the outputs

Under `work/runs/van/test/ours_61000/`, check the following files.

| Path | Contents |
|---|---|
| `renders/` | Composite images for the held-out views |
| `gt/` | Reference photographs |
| `vis/specular_*.png` | Predicted reflections |
| `vis/transmitted_*.png` | Predicted transmission |

The full run calls the upstream `metrics.py` to score the rendered images. The reporting script checks the resulting JSON files. See [the note on the empty Van mask](experiments.md#why-van-has-29-masked-scores) when interpreting per-view results.

### Optional local cache

If you have access to the team’s local backup, copy the following files from `local/Transfer/` to `work/cache/` on the server before setup. The installer still needs access to a Python package index.

~~~text
official.bundle
nvdiffrast-0.3.3.zip
vgg16-397923af.pth
vgg.pth
rt-splatting.zip
~~~

If you have the smaller `02-van.zip` archive, complete the RT environment setup first. Replace the Van download command with the three commands below, then run the pilot and full training commands as usual.

~~~bash
python -m zipfile -e work/cache/02-van.zip work/van-cache
ln -s "$PWD/work/van-cache/official/data/rt-splatting/van" work/van
python scripts/check_scene.py work/van --csv work/van-split.csv
~~~

## 3. Tongji display case

The original videos, full image set, camera poses, and models are stored locally. Choose one of the two starting points below. To adapt this workflow to a different scene, annotate new keyframes and update the frame counts, image dimensions, camera paths, and split checks. The supplied scripts expect our three recordings and a specific 200-frame split.

### Option A. Start with the prepared scene

Copy the contents of `local/Results/showcase-full-20261226-195854/scene/` to `work/Showcase/scene/` on the server. Keep the images, masks, and sparse reconstruction together. Set the scene path and proceed to [training](#train-on-the-display-case).

~~~bash
SCENE="$PWD/work/Showcase/scene"
~~~

### Option B. Start with the recordings

Place the three recordings in `work/videos/`. We used `middle.mp4` for the middle pass, `up.mp4` for the high pass, and `down.mp4` for the low pass. We left the additional `move.mp4` recording out of training.

**Extract frames and recover camera poses.** The first command samples three frames per second. The next two install pycolmap and run sparse reconstruction.

~~~bash
python scripts/frames.py work/videos
bash scripts/setup.sh sfm
bash scripts/showcase.sh sfm
~~~

If you already have `local/Transfer/Showcase-1080p.zip`, copy it to the repository root on the server. Replace the first command with `python -m zipfile -e Showcase-1080p.zip work`.

Expect 200 JPEGs at 1920 × 1080 pixels in `work/Showcase/input/`. When reconstruction finishes, look for `SFM_DONE` and inspect `summary.txt` and `trajectory.png` in the reconstruction directory.

**Track the glass with SAM 2.** The setup script creates a separate virtual environment for SAM 2 so the main environment can keep PyTorch 2.0.1. The nine polygons in [seeds.json](../scripts/seeds.json) use the original 1920 × 1080 frame coordinates. For each pass, tracking starts at the middle annotated keyframe and propagates in both directions.

~~~bash
bash scripts/setup.sh sam
bash scripts/showcase.sh track
~~~

**Review the masks.** The following commands select the most recent reconstruction and tracking directories. If you have multiple runs, set `SFM` and `TRACK` to a matching pair.

~~~bash
SFM=$(ls -dt work/Showcase/sfm-* | head -n 1)
TRACK=$(ls -dt work/Showcase/tracking-* | head -n 1)
bash scripts/showcase.sh review "$SFM" "$TRACK"
~~~

The review step maps masks into the coordinate system of the undistorted images. Inspect the overlays and `coverage.csv` under `$SFM/review-*/`. Check the glass edges, objects inside the case, and any sudden changes in mask area between frames. Once the masks align with the glass, copy them into the scene directory.

~~~bash
bash scripts/showcase.sh accept "$SFM" "$TRACK"
SCENE="$PWD/$SFM/scene"
~~~

### Train on the display case

The directory named by `SCENE` should contain `images/`, `sparse/0/`, and `transparent_masks/`. Set `SCENE` again if you open a new terminal. Check the camera models, image dimensions, and masks before estimating the scene bounds.

~~~bash
python scripts/check_scene.py "$SCENE" --csv work/showcase-split.csv
python scripts/scope.py --scene "$SCENE"
~~~

The original reconstruction registered all 200 views, with 175 for training and 25 for testing. Check that the projected sphere in `work/scope/scope-preview.jpg` covers the glass. The script estimates the bounds from training views only. Run it again after moving the scene directory or rerunning COLMAP.

~~~bash
python scripts/run.py showcase --scene "$SCENE" --pilot --run
python scripts/run.py showcase --scene "$SCENE" --run
~~~

Inspect all 25 test renders after the 1,500-step pilot. The full run saves the model at steps 15,000, 30,000, 45,000, and 61,000. Keep the full run directory, especially `cfg_args`, `cameras.json`, and the final iteration’s `point_cloud.ply`, `light_mlp.pt`, and `dir_encoding.pt`.

## 4. 3DGS baseline

Complete the full RT-Splatting run on the display case first. Use the same Python environment and scene for standard 3DGS. The setup script builds the baseline rasterizer separately.

~~~bash
bash scripts/setup.sh baseline
python scripts/run.py baseline --scene "$SCENE" --run
python scripts/report.py --rt work/runs/showcase --baseline work/runs/baseline
~~~

The baseline trains for 30,000 steps. The script checks camera order and reference images, copies the same test masks, and scores the renders with RT-Splatting’s evaluation code. If your RT-Splatting run uses a different output directory, pass `--reference path/to/rt-run` to the baseline command and update the `--rt` path in the report command. See the [evaluation protocol](experiments.md).

## 5. Visualization

### Offline reflection viewer

The viewer generator requires Pillow. Copy the full test output to your computer, keeping the `test/ours_61000/` directory structure under each run. Run either command below and open the resulting HTML file in a browser. Choose a new output filename each time.

~~~bash
python scripts/viewer.py work/runs/showcase work/Showcase.html
python scripts/viewer.py work/runs/van work/Van.html
~~~

The self-contained viewer lets you switch between test views, compare the composite with the original photo, inspect the two predicted layers, and adjust the strength of the reflection.

### Novel-view flythroughs

Use the Linux GPU environment with the RT-Splatting extensions installed. Load a checkpoint you trained or obtained from a trusted source. The script interpolates camera poses for the selected scene and exports the camera path and three videos. The FFmpeg command places the composite, reflection, and transmission side by side.

~~~bash
python scripts/tour.py showcase work/runs/showcase work/tour-showcase
python scripts/tour.py van work/runs/van work/tour-van
D=work/tour-showcase
ffmpeg -n -i "$D/Composite.mp4" -i "$D/Reflection.mp4" -i "$D/Transmission.mp4" -filter_complex "hstack=inputs=3" -c:v libx264 -pix_fmt yuv420p "$D/three-layers.mp4"
~~~

### Reconstruction video

Install FFmpeg, Pillow, NumPy, and either DejaVu Sans on Linux or Segoe UI on Windows. Supply the prepared scene, the training run, the original middle recording, and the composite flythrough. Choose separate, unused directories for the preview and the final export.

~~~bash
python scripts/process.py "$SCENE" work/runs/showcase work/videos/middle.mp4 work/tour-showcase/Composite.mp4 work/process-preview --preview
python scripts/process.py "$SCENE" work/runs/showcase work/videos/middle.mp4 work/tour-showcase/Composite.mp4 work/process
~~~

The script builds a 25-second video using our 200-frame sequence. It assembles the montage from undistorted images. The classroom presentation also includes custom titles and a recording of the slider demo. We keep the original videos and slide deck locally.

## 6. README figures

**Chart.** Run `python scripts/figures.py` to recreate the gain chart from the tracked JSON files. This requires only the Python standard library and writes `work/figures/gains.svg`.

**Image comparisons.** After training both models, install FFmpeg and run the command below to extract six matching crops from views 11 and 18. The crop coordinates assume the original 947 × 532 test renders. We use these crops for display only.

~~~bash
python scripts/figures.py --rt work/runs/showcase/test/ours_61000 --baseline work/runs/baseline/test/ours_30000/renders
~~~

**Animation.** The README uses a 20-second, three-panel flythrough prepared for the presentation. Run `python scripts/figures.py --video path/to/Showcase-Flythrough.mp4` to extract seconds 2.5 through 14.5 and export an 832 × 468 looping GIF at twice the original speed and 11 frames per second. You can also supply your own edited video with the same aspect ratio.
