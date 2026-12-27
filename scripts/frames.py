"""Extract the three showcase passes at 3 fps, keeping the fourth clip out of training."""
import argparse
from pathlib import Path
import subprocess

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("videos", type=Path, help="Directory containing middle.mp4, up.mp4 and down.mp4")
source = cli.parse_args().videos
dst = Path(__file__).resolve().parents[1] / "work/Showcase/input"
if dst.exists():
    cli.error(f"{dst} already exists. Use a fresh work directory.")
for route in ("middle", "up", "down"):
    if not (source / (route + ".mp4")).is_file():
        cli.error(f"Missing {route}.mp4")
dst.mkdir(parents=True)
for route in ("middle", "up", "down"):
    subprocess.run(["ffmpeg", "-nostdin", "-n", "-v", "error", "-threads", "4",
                    "-i", str(source / (route + ".mp4")), "-map", "0:v:0", "-vf",
                    "fps=3,scale=1920:1080:flags=lanczos:out_range=full,format=yuvj420p",
                    "-threads", "3", "-q:v", "2", str(dst / (route + "_%04d.jpg"))], check=True)
    print(route, len(list(dst.glob(route + "_*.jpg"))))
