#!/usr/bin/env bash
# Prepare only the selected component, from any working directory.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ "$(uname -s)" == Linux ]] || { echo 'Use the Linux GPU machine.'; exit 1; }
python -c 'import sys; assert sys.version_info[:2] == (3,10), "Use Python 3.10"'
mkdir -p work/cache
export MAX_JOBS="${MAX_JOBS:-4}"
cache="$PWD/work/cache"
checkout() {
    local path="$1" url="$2" commit="$3"
    if [[ ! -d "$path/.git" ]]; then
        git clone "$url" "$path"
        git -C "$path" checkout --detach "$commit"
    fi
    [[ "$(git -C "$path" rev-parse HEAD)" == "$commit" ]] || { echo "Wrong revision in $path"; exit 1; }
}
weight() {
    local file="$cache/$1" url="$2" sha="$3"
    if [[ ! -s "$file" ]]; then
        curl -fL --retry 3 -C - "$url" -o "$file.part"
        echo "$sha  $file.part" | sha256sum -c -
        mv "$file.part" "$file"
    fi
    echo "$sha  $file" | sha256sum -c -
}
case "${1:-rt}" in
rt)
    for bin in git nvcc g++ nvidia-smi curl; do command -v "$bin" >/dev/null; done
    nvcc --version | grep 'release 11.8'
    url=https://github.com/sjj118/RT-Splatting.git
    if [[ -s "$cache/official.bundle" ]]; then url="$cache/official.bundle"; fi
    checkout work/official "$url" 3f45b3cac4be04db9f3092234666b695991b268a
    if ! python -c 'import torch, torchvision; assert torch.__version__.split("+")[0]=="2.0.1" and torch.version.cuda=="11.8" and torchvision.__version__.split("+")[0]=="0.15.2"' 2>/dev/null; then
        python -m pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 --index-url https://download.pytorch.org/whl/cu118
    fi
    python -m pip install -r work/official/requirements.txt 'numpy<2' 'pillow>=9.4' wheel
    nv='git+https://github.com/NVlabs/nvdiffrast.git@729261dc64c4241ea36efda84fbf532cc8b425b8'
    if [[ -s "$cache/nvdiffrast-0.3.3.zip" ]]; then nv="$cache/nvdiffrast-0.3.3.zip"; fi
    python -m pip install --no-build-isolation ./work/official/submodules/simple-knn ./work/official/submodules/diff-surfel-anych "$nv"
    weight vgg16-397923af.pth https://download.pytorch.org/models/vgg16-397923af.pth 397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0
    weight vgg.pth https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/vgg.pth a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868
    target="$(python -c 'import torch;print(torch.hub.get_dir())')/checkpoints"
    mkdir -p "$target"
    for f in vgg.pth vgg16-397923af.pth; do
        if [[ ! -e "$target/$f" ]]; then cp "$cache/$f" "$target/$f"; fi
        cmp "$cache/$f" "$target/$f"
    done
    (cd work/official && python -c 'import torch, simple_knn._C, diff_surfel_anych._C, nvdiffrast.torch, open3d; assert torch.cuda.is_available(); from lpipsPyTorch import LPIPS; LPIPS(net_type="vgg").cuda()')
    python -m pip freeze > work/environment.txt
    ;;
van)
    if [[ ! -f "$cache/rt-splatting.zip" ]]; then
        python -m pip install "gdown>=5,<6"
        python -m gdown --continue 'https://drive.google.com/uc?id=158csX1-Yp8Kv4646PpfPzljt-UQk9mFv' -O "$cache/rt-splatting.zip"
    fi
    echo "4730d0f51a3319ab79566d661aab4dc4262551a609da39dbb6bf54c67b669718  $cache/rt-splatting.zip" | sha256sum -c -
    python scripts/extract_van.py
    python scripts/check_scene.py work/van --csv work/van-split.csv
    ;;
sfm)
    python -m pip install pycolmap==3.12.6 'numpy<2' matplotlib pillow
    ;;
sam)
    checkout work/sam2-src https://github.com/facebookresearch/sam2.git 2b90b9f5ceec907a1c18123530e92e794ad901a4
    weight sam2.1_hiera_small.pt https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt 6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38
    python -m venv work/sam-env
    py=work/sam-env/bin/python
    "$py" -m pip install torch==2.5.1 torchvision==0.20.1 'numpy>=1.24.4,<2' 'pillow>=9.4' hydra-core==1.3.2 'iopath>=0.1.10' tqdm
    PYTHONPATH="$PWD/work/sam2-src" "$py" -c 'import torch; from sam2.build_sam import build_sam2_video_predictor; assert torch.cuda.is_available()'
    ;;
baseline)
    checkout work/3dgs https://github.com/graphdeco-inria/gaussian-splatting.git 472689c0dc70417448fb451bf529ae532d32c095
    checkout work/raster https://github.com/graphdeco-inria/diff-gaussian-rasterization.git 59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d
    checkout work/raster/third_party/glm https://github.com/g-truc/glm.git 5c46b9c07008ae65cb81ab79cd677ecc1934b903
    (cd work/raster && python setup.py build_ext --inplace)
    PYTHONPATH="$PWD/work/raster" python -c 'import diff_gaussian_rasterization._C, simple_knn._C'
    ;;
*) echo "Usage: bash scripts/setup.sh rt|van|sfm|sam|baseline"; exit 2 ;;
esac
echo "Ready: ${1:-rt}"
