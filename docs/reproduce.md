# 从头复现 RT-Splatting

从项目根目录运行下面的命令。只想核对幻灯片上的数据时，在 Windows 或 Linux 上执行 `python scripts/report.py` 即可。以下完整训练流程面向 Linux GPU 服务器，采用原实验设置。每个区块最后都应检查输出，再进入下一步。

## 1. 准备环境

本组使用单张 RTX 4090 24 GB、Python 3.10、PyTorch 2.0.1+cu118、torchvision 0.15.2+cu118、CUDA Toolkit 11.8。选择带 nvcc 的开发镜像，并准备 Git、curl、g++、FFmpeg 和 conda。建议把项目放在 Linux 实例的本地磁盘，在独立环境里操作。

~~~bash
conda create -n tongji-rt python=3.10 -y
conda activate tongji-rt
nvidia-smi
nvcc --version
bash scripts/setup.sh rt
~~~

脚本把上游下载到 `work/official`，编译 CUDA 扩展并准备评测权重。成功时输出 `Ready: rt`，安装清单保存在 `work/environment.txt`。已有匹配的专用镜像可直接运行安装脚本。第三方 Python 依赖沿用上游要求，部分版本会随安装时间变化。

| 组件 | 本次采用的版本 |
|---|---|
| [RT-Splatting](https://github.com/sjj118/RT-Splatting) | 3f45b3cac4be04db9f3092234666b695991b268a |
| [nvdiffrast](https://github.com/NVlabs/nvdiffrast) | 0.3.3，729261dc64c4241ea36efda84fbf532cc8b425b8 |
| [pycolmap](https://github.com/colmap/colmap) | 3.12.6，CPU 稀疏重建 |
| [SAM 2](https://github.com/facebookresearch/sam2) | 2b90b9f5ceec907a1c18123530e92e794ad901a4，SAM 2.1 Hiera Small |
| [标准 3DGS](https://github.com/graphdeco-inria/gaussian-splatting) | 472689c0dc70417448fb451bf529ae532d32c095 |
| [光栅器](https://github.com/graphdeco-inria/diff-gaussian-rasterization) / [GLM](https://github.com/g-truc/glm) | 59f5f77 / 5c46b9c，完整版本见安装脚本 |

## 2. 官方 Van

~~~bash
bash scripts/setup.sh van
python scripts/run.py van --pilot --run
python scripts/run.py van --run
python scripts/report.py --van work/runs/van
~~~

- 下载[作者自采场景压缩包](https://drive.google.com/drive/folders/1mmKcm1Fb5djX3B_PDKfC7XyfQ38_p5nl)约 1.28 GB，按原实验包的 SHA-256 校验，只解出 Van 的图片、稀疏重建和掩码。作者如果替换了压缩包，请先核对版本。网络受限时可先把原包传到 `work/cache/rt-splatting.zip`。
- 试跑 1,000 步，完整训练 61,000 步。试跑和正式训练分别从头开始。Van 沿用固定版本 `eval.sh` 的分辨率、包围范围、坐标轴和初始化设置。
- 去掉 `--run` 可以只打印命令。新运行目录必须为空且尚未创建。重跑用 `--output work/runs/van-v2`，后续命令也换成新目录。训练日志在运行目录的 `run.log`。
- 长任务可在 tmux 会话中执行。保持服务器实例运行；关掉本地电脑前先从会话分离。
- 检查 `test/ours_61000/renders/`、`gt/`、`vis/specular_*.png` 和 `vis/transmitted_*.png`。基于图像的真实评测由运行脚本调用上游 `metrics.py` 完成。

### 已有本组离线缓存时

可从本地私有目录 `local/Transfer/` 选取以下文件上传至服务器的 `work/cache/`。安装脚本会先找缓存，Python 包仍需能从软件源安装。

~~~text
official.bundle
nvdiffrast-0.3.3.zip
vgg16-397923af.pth
vgg.pth
rt-splatting.zip
~~~

如果只上传了已拆分的 `02-van.zip`，执行上面的 rt 安装后，用下面三行替代 `bash scripts/setup.sh van`，然后照常试跑和正式训练。

~~~bash
python -m zipfile -e work/cache/02-van.zip work/van-cache
ln -s "$PWD/work/van-cache/official/data/rt-splatting/van" work/van
python scripts/check_scene.py work/van --csv work/van-split.csv
~~~

## 3. 同济展示柜

同济原片、图像、相机和模型保存在本地。这里提供两种入口。若使用自己的场景，请重新标注关键帧，并调整采样数量、图像尺寸、轨迹及相应检查。当前脚本对本组的三段视频和数据划分做了专门校验。

### 入口 A　直接用已处理的场景

把本地的 `local/Results/showcase-full-20261226-195854/scene/` 复制到服务器 `work/Showcase/scene/`，确保图片、掩码和稀疏点文件在同一个场景目录下。跳到下方的“训练展示柜”。

~~~bash
SCENE="$PWD/work/Showcase/scene"
~~~

### 入口 B　从三段原片重建相机和掩码

把本组的 `middle.mp4`、`up.mp4`、`down.mp4` 放在服务器的 `work/videos/`。其中 middle 是平拍，up 是高机位，down 是低机位。额外的 move 视频未参与训练。

~~~bash
python scripts/frames.py work/videos
bash scripts/setup.sh sfm
bash scripts/showcase.sh sfm
~~~

也可以把已抽帧的 `local/Transfer/Showcase-1080p.zip` 放到服务器根目录下的项目文件夹，用 `python -m zipfile -e Showcase-1080p.zip work` 替代抽帧。预期在 `work/Showcase/input/` 得到 200 张 1920 × 1080 的 JPG。重建完成后查看输出的 `SFM_DONE`、`summary.txt` 和 `trajectory.png`。

SAM 2 使用单独的虚拟环境，保留主环境的 PyTorch 2.0.1。跟踪从原始抽帧图开始。九个手工多边形在 `scripts/seeds.json`，坐标对应 1920 × 1080 原图。每条路径以中间关键帧为起点向前、向后传播。

~~~bash
bash scripts/setup.sh sam
bash scripts/showcase.sh track
~~~

如果只有一组输出，可按下面的命令选定目录；存在多次实验时，把 SFM 和 TRACK 分别设成对应的实际目录。

~~~bash
SFM=$(ls -dt work/Showcase/sfm-* | head -n 1)
TRACK=$(ls -dt work/Showcase/tracking-* | head -n 1)
bash scripts/showcase.sh review "$SFM" "$TRACK"
~~~

检查 `$SFM/review-*/` 下的叠色预览与 `coverage.csv`。这一步已将掩码映射到去畸变图像坐标。留意边框、柜内物品和相邻帧面积跳变。确认覆盖正确后再执行以下命令。

~~~bash
bash scripts/showcase.sh accept "$SFM" "$TRACK"
SCENE="$PWD/$SFM/scene"
~~~

### 训练展示柜

SCENE 应指向含 `images/`、`sparse/0/`、`transparent_masks/` 的目录。若重新打开终端，先重新设置该变量。相机模型与掩码均按去畸变后的图片核对。

~~~bash
python scripts/check_scene.py "$SCENE" --csv work/showcase-split.csv
python scripts/scope.py --scene "$SCENE"
~~~

预期为 200 个注册视角，175 个训练、25 个测试。查看 `work/scope/scope-preview.jpg`，确认估计球体的投影覆盖了玻璃区域。范围估计仅使用训练视角。移动场景目录或重新运行 COLMAP 后应重新估计。

~~~bash
python scripts/run.py showcase --scene "$SCENE" --pilot --run
python scripts/run.py showcase --scene "$SCENE" --run
~~~

试跑 1,500 步，检查 25 张测试渲染。完整运行在第 15,000、30,000、45,000 和 61,000 步保存模型。保留整个运行目录，尤其是 `cfg_args`、`cameras.json` 和最终迭代目录里的 `point_cloud.ply`、`light_mlp.pt`、`dir_encoding.pt`。

## 4. 标准 3DGS 对照

在同一个 RT 环境里使用单独编译的基线光栅器。先跑完展示柜的 RT 完整训练。

~~~bash
bash scripts/setup.sh baseline
python scripts/run.py baseline --scene "$SCENE" --run
python scripts/report.py --rt work/runs/showcase --baseline work/runs/baseline
~~~

基线运行 30,000 步。脚本会核对两个模型的相机顺序及测试真值图，再复制同一套测试掩码，用 RT-Splatting 的指标代码评测。RT 运行路径有变化时加 `--reference 新路径`。详见[实验口径](experiments.md)。

## 5. 可视化

### 离线滑块

生成器只依赖 Pillow。可将完整测试图目录传回本机，按下面的命令生成自包含 HTML，再用浏览器打开。输出文件须为新文件。页面支持切换测试视角、原图、合成、反射和透射。

~~~bash
python scripts/viewer.py work/runs/showcase work/Showcase.html
python scripts/viewer.py work/runs/van work/Van.html
~~~

### 新视角漫游

在装有 RT 扩展的 Linux GPU 机器上执行。加载自己训练或确认来源的模型。脚本按原场景的相机序列插值，输出 `Composite.mp4`、`Reflection.mp4`、`Transmission.mp4` 和相机路径。可用 FFmpeg 将三路视频横向拼接。

~~~bash
python scripts/tour.py showcase work/runs/showcase work/tour-showcase
python scripts/tour.py van work/runs/van work/tour-van
D=work/tour-showcase
ffmpeg -n -i "$D/Composite.mp4" -i "$D/Reflection.mp4" -i "$D/Transmission.mp4" -filter_complex "hstack=inputs=3" -c:v libx264 -pix_fmt yuv420p "$D/three-layers.mp4"
~~~

### 展示柜重建过程短片

需要 FFmpeg、Pillow、NumPy 和 Linux 的 DejaVu Sans 字体，或 Windows 的 Segoe UI。输入是展示柜场景、训练结果、平拍原片和合成漫游视频。预览和正式导出各使用一个新目录。

~~~bash
python scripts/process.py "$SCENE" work/runs/showcase work/videos/middle.mp4 work/tour-showcase/Composite.mp4 work/process-preview --preview
python scripts/process.py "$SCENE" work/runs/showcase work/videos/middle.mp4 work/tour-showcase/Composite.mp4 work/process
~~~

该脚本按本组 200 帧的顺序生成 25 秒短片，拼图取自去畸变后的场景图片。课堂成片还包含单独排版的片头、标题与滑块录屏。原视频和最终课件保留在本地。

## 6. 首页图表与动图

用仓库自带的 JSON 重新生成 25 个测试视角的掩码 PSNR 增益图，只需运行 `python scripts/figures.py`。输出位于 `work/figures/gains.svg`。

如已训练展示柜的两组模型，安装 FFmpeg 后可按相同坐标裁出视角 11 和 18 的六张图片。脚本使用原实验 947 × 532 的测试输出，裁图仅用于展示。

~~~bash
python scripts/figures.py --rt work/runs/showcase/test/ours_61000 --baseline work/runs/baseline/test/ours_30000/renders
~~~

动图使用本组已排版的 20 秒漫游成片。用 `python scripts/figures.py --video path/to/Showcase-Flythrough.mp4` 截取第 2.5 至 14.5 秒，以两倍速、每秒 11 帧导出 832 × 468 的循环 GIF。可传入自己剪辑的同尺寸比例视频。
