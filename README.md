# RT-Splatting 复现｜同济校园里的玻璃展示柜

<p align="center">
  <strong>CVPR 2026 Highlight 论文复现 · 同济大学计算机图形学课程项目</strong><br>
  <a href="https://arxiv.org/abs/2605.18263">论文</a> ·
  <a href="https://sjj118.github.io/RT-Splatting/">作者项目页</a> ·
  <a href="https://github.com/sjj118/RT-Splatting/tree/3f45b3cac4be04db9f3092234666b695991b268a">上游代码</a> ·
  <a href="docs/reproduce.md">复现指南</a> ·
  <a href="docs/experiments.md">评测说明</a>
</p>

**相机绕着展示柜移动时，玻璃上的倒影会滑过扇面。模型能把它们分开吗？** 我们先复现了作者的 Van 场景，再用手机从三个高度拍摄同济校园里的展示柜，用 175 个视角训练，留出 25 个视角测试。

<p align="center">
  <img src="assets/showcase.gif" width="832" alt="同济展示柜新视角漫游。左侧是合成画面，右上为反射层，右下为透射层。">
</p>

左侧是模型从新视角渲染的画面。看右上角，玻璃顶面的亮斑随视角变化。再看右下角，透过玻璃仍然能看清扇子上的熊猫。两层均由模型估计。动图截取自本组漫游视频，按两倍速循环播放。

## 玻璃上的倒影，哪一种更接近实拍？

下面各行来自同一个测试视角的相同位置，点击可查看原尺寸裁图。分数按该视角的完整掩码图计算。

**视角 11 · 柜顶深色倒影**　这是增益最大的视角。实拍中玻璃顶面有一块深色倒影，标准 3DGS 将这一带渲染成浅灰色，RT-Splatting 恢复了深色区域，轮廓仍比实拍柔和。

| 实拍参考 | 标准 3DGS | RT-Splatting |
|:---:|:---:|:---:|
| [![视角 11 实拍](assets/00011-gt.png)](assets/00011-gt.png) | [![视角 11 标准 3DGS](assets/00011-3dgs.png)](assets/00011-3dgs.png) | [![视角 11 RT-Splatting](assets/00011-rt.png)](assets/00011-rt.png) |
| 掩码 PSNR ↑ | 27.43 dB | **32.36 dB** |

**视角 18 · 俯看扇面与玻璃边缘**　这个视角的增益恰好是中位数。两种方法都保留了扇面的图案，玻璃上沿与背景条纹的差别更细微。

| 实拍参考 | 标准 3DGS | RT-Splatting |
|:---:|:---:|:---:|
| [![视角 18 实拍](assets/00018-gt.png)](assets/00018-gt.png) | [![视角 18 标准 3DGS](assets/00018-3dgs.png)](assets/00018-3dgs.png) | [![视角 18 RT-Splatting](assets/00018-rt.png)](assets/00018-rt.png) |
| 掩码 PSNR ↑ | 34.56 dB | **36.10 dB** |

## 全部 25 个测试视角

RT-Splatting 在 **25 个视角**上的掩码 PSNR 均高于标准 3DGS，平均提升 **1.81 dB**。图中每根柱子代表一个视角，虚线表示平均增益，绿色标出上面两组裁图。

![逐视角掩码 PSNR 增益，范围为 0.28 至 4.93 dB，视角 11 最高，视角 18 位于中位数](assets/gains.svg)

| 场景与方法 | 训练步数 | 测试视角 | 整图 PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | 掩码 PSNR ↑ (dB) |
|---|---:|---:|---:|---:|---:|---:|
| 同济展示柜 · 标准 3DGS | 30,000 | 25 | 27.78 | **0.8945** | 0.1193 | 32.14 |
| 同济展示柜 · RT-Splatting | 61,000 | 25 | **28.24** | 0.8939 | **0.1123** | **33.94** |
| Van · RT-Splatting | 61,000 | 30 | 23.68 | 0.7770 | 0.2298 | 31.76 |

整图 SSIM 很接近，标准 3DGS 略高。展示柜的两组实验共用相机、测试划分和评测掩码，训练步数及掩码监督不同，因此结果反映两套配置的整体差异。Van 有 29 个有效测试掩码。[查看指标计算和空掩码处理](docs/experiments.md)。

## 快速复现

只核对结果时，安装 Python 3.10 或更新版本即可。以下命令会下载本仓库并用标准库重新计算三个实验的各项均值。

~~~bash
git clone https://github.com/Jambity11/Tongji-RT-Splatting.git
cd Tongji-RT-Splatting
python scripts/report.py
~~~

预期输出的最后一行如下。

~~~text
Masked PSNR: 25/25 improved, mean +1.8051 dB, largest +4.93 dB (00011.png)
~~~

| 目标 | 需要什么 | 入口 |
|---|---|---|
| 重新绘制增益图 | Python 标准库 | `python scripts/figures.py` |
| 从头训练官方 Van | Linux NVIDIA GPU、官方数据和代码 | [环境与 Van](docs/reproduce.md#1-准备环境) |
| 重做同济展示柜及 3DGS 对照 | 本组原片或去畸变场景、Linux GPU | [校园实验](docs/reproduce.md#3-同济展示柜) |
| 浏览反射与透射、生成漫游视频 | 测试图或完整训练检查点 | [可视化](docs/reproduce.md#5-可视化) |

## 目录

- [scripts/](scripts/) 包含依赖安装、数据准备、相机恢复、玻璃分割、训练、评测及可视化入口。
- [metrics/](metrics/) 保存三组实验的汇总和逐视角指标。可直接核对，不含照片和模型。
- [docs/](docs/) 说明复现命令、实验口径及数据要求。
- [assets/](assets/) 收录本页的动态演示、测试视角裁图和增益图。[生成方法](docs/reproduce.md#6-首页图表与动图)
- [汇报材料/](汇报材料/) 包含[四人提纲](汇报材料/01-汇报思路.md)、[英文讲稿](汇报材料/02-English-Script.md)和[中文讲稿](汇报材料/03-中文讲稿.md)。

本地的 `work/` 存放依赖和新实验，`local/` 保留原始拍摄、训练备份、旧服务器工具和离线演示。两者以及含视频的演示文稿、压缩包均由 [.gitignore](.gitignore) 排除。公开部分支持从官方数据复现 Van 和离线复算两组实验数字。同济场景的原始拍摄与模型仅在本地保留，精确重训需要本组素材。

## 引用与归属

本项目是同济大学计算机图形学课程复现。训练和渲染由以下上游项目提供，安装脚本按指定版本单独获取。使用相应代码、数据和模型时请参阅各项目的许可与数据说明。

1. Ji Shi 等，[*RT-Splatting: Joint Reflection-Transmission Modeling with Gaussian Splatting*](https://openaccess.thecvf.com/content/CVPR2026/papers/Shi_RT-Splatting_Joint_Reflection-Transmission_Modeling_with_Gaussian_Splatting_CVPR_2026_paper.pdf)，CVPR 2026。
2. Bernhard Kerbl 等，[*3D Gaussian Splatting for Real-Time Radiance Field Rendering*](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)，SIGGRAPH 2023。
3. Johannes L. Schönberger 和 Jan-Michael Frahm，[*Structure-from-Motion Revisited*](https://openaccess.thecvf.com/content_cvpr_2016/papers/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.pdf)，CVPR 2016。
4. Nikhila Ravi 等，[*SAM 2: Segment Anything in Images and Videos*](https://openreview.net/forum?id=Ha6RTeWMd0)，ICLR 2025。
