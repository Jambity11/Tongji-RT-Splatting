"""Recreate the README gain chart and optionally the matched crops and tour GIF."""
import argparse
import json
from pathlib import Path
from statistics import mean, median
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def scores(name):
    data = json.loads((ROOT / f"metrics/showcase_{name}_per_view.json").read_text())
    return next(iter(data.values()))["Masked PSNR"]


def chart(output):
    rt, gs = scores("rt"), scores("3dgs")
    keys = [f"{i:05d}.png" for i in range(25)]
    gains = [rt[k] - gs[k] for k in keys]
    assert gains[11] == max(gains) and gains[18] == median(gains)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="292" viewBox="0 0 960 292">',
        '<title>Masked PSNR gain over 3DGS by test view (dB)</title>',
        '<rect width="960" height="292" rx="12" fill="#0b151c"/>',
        '<g font-family="Arial, sans-serif" font-size="14" fill="#bdced8">',
        '<text x="28" y="34" font-size="19" font-weight="bold" fill="white">Masked PSNR gain over 3DGS (dB)</text>',
        f'<text x="930" y="34" text-anchor="end" font-size="17" fill="#91eed4">Mean +{mean(gains):.2f} dB</text>',
    ]
    for n in range(6):
        y = 236 - 32 * n
        svg.append(f'<path d="M48 {y}H934" stroke="#2c3d45"/><text x="26" y="{y+5}">{n}</text>')
    for i, gain in enumerate(gains):
        x, h = 71 + i * 35, gain * 32
        focus = i in (11, 18)
        fill = "#86f4d5" if focus else "#5799bf"
        svg.append(f'<rect x="{x-11}" y="{236-h:.2f}" width="22" height="{h:.2f}" rx="3" fill="{fill}">'
                   f'<title>{i:05d}.png  +{gain:.4f} dB</title></rect>')
        label = "#86f4d5" if focus else "#bdced8"
        svg.append(f'<text x="{x}" y="263" fill="{label}" text-anchor="middle">{i:02d}</text>')
        if focus:
            svg.append(f'<text x="{x}" y="{225-h:.2f}" text-anchor="middle" font-size="16" '
                       f'font-weight="bold" fill="#86f4d5">+{gain:.2f}</text>')
    y = 236 - mean(gains) * 32
    svg.extend([f'<path d="M48 {y:.2f}H934" stroke="#91eed4" stroke-dasharray="5 5"/>', '</g></svg>'])
    (output / "gains.svg").write_text("\n".join(svg) + "\n", encoding="utf-8")


def crops(output, rt, baseline):
    # Native 947 x 532 renders. Use identical crop coordinates across each row.
    for view, x, y in [("00011", 286, 66), ("00018", 207, 70)]:
        for method, folder in [("gt", rt/"gt"), ("3dgs", baseline), ("rt", rt/"renders")]:
            subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", folder/f"{view}.png",
                            "-vf", f"crop=512:288:{x}:{y}", "-frames:v", "1",
                            output/f"{view}-{method}.png"], check=True)


def tour(output, video):
    filters = ("[0:v]setpts=0.50*PTS,fps=11,scale=832:468:flags=lanczos,split=2[a][b];"
               "[a]palettegen=stats_mode=full:max_colors=160[p];"
               "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", "2.5", "-t", "12",
                    "-i", video, "-filter_complex", filters, "-loop", "0", output/"showcase.gif"], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT/"work/figures")
    p.add_argument("--rt", type=Path, help="RT test/ours_61000 folder containing gt and renders")
    p.add_argument("--baseline", type=Path, help="3DGS test/ours_30000/renders folder")
    p.add_argument("--video", type=Path, help="Original 20-second three-panel classroom video")
    args = p.parse_args()
    if bool(args.rt) != bool(args.baseline):
        p.error("Supply --rt and --baseline together")
    args.output.mkdir(parents=True, exist_ok=True)
    chart(args.output)
    if args.rt:
        crops(args.output, args.rt, args.baseline)
    if args.video:
        tour(args.output, args.video)
