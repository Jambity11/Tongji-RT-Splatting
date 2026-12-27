#!/usr/bin/env bash
# Track masks on original frames, then align them with the undistorted COLMAP view.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
    sfm) CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -u scripts/reconstruct.py ;;
    track) work/sam-env/bin/python -u scripts/masks.py track ;;
    review) python scripts/masks.py review "${2:?Provide the sfm directory}" "${3:?Provide tracking directory}" ;;
    accept)
        sfm="${2:?Provide the sfm directory}"
        tracking="${3:?Provide tracking directory}"
        masks="$sfm/review-$(basename "$tracking")/transparent_masks"
        [[ -f "$tracking/DONE" && -d "$masks" && -d "$sfm/scene/images" ]]
        [[ ! -e "$sfm/scene/transparent_masks" ]] || { echo "Masks already exist"; exit 1; }
        [[ "$(find "$masks" -maxdepth 1 -name '*.png' | wc -l)" -eq 200 ]]
        cp -r "$masks" "$sfm/scene/transparent_masks"
        python scripts/check_scene.py "$sfm/scene" --csv "$sfm/split.csv"
        ;;
    *) echo 'Use sfm | track | review SFM TRACKING | accept SFM TRACKING'; exit 2 ;;
esac
