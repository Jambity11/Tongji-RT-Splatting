"""Plan or execute one training run. Work directories are relative to the project."""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
RT = WORK / "official"


def match_baseline(ref, out):
    """Use the same 25 views, pixel-identical GT images and evaluation masks."""
    from PIL import Image, ImageChops

    def order(run):
        return [c["img_name"] for c in json.loads((run/"cameras.json").read_text())]

    if order(ref) != order(out):
        raise ValueError("The two camera lists differ")
    comparison = ref / "test/ours_61000"
    target = out / "test/ours_30000"
    masks = target / "transparent_masks"
    masks.mkdir()
    for i in range(25):
        name = f"{i:05d}.png"
        with Image.open(comparison / "gt" / name) as a, Image.open(target / "gt" / name) as b:
            if a.size != b.size or ImageChops.difference(a.convert("RGB"), b.convert("RGB")).getbbox():
                raise ValueError(f"Ground truth mismatch: {name}")
        shutil.copyfile(comparison / "transparent_masks" / name, masks / name)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["van", "showcase", "baseline"])
    cli.add_argument("--scene", type=Path, help="Undistorted scene with transparent_masks/")
    cli.add_argument("--reference", type=Path, default=WORK / "runs/showcase")
    cli.add_argument("--output", type=Path)
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--run", action="store_true", help="Execute commands on the GPU")
    args = cli.parse_args()
    van, baseline = args.mode == "van", args.mode == "baseline"
    if not van and not args.scene:
        cli.error("Showcase and baseline require --scene")
    if baseline and args.pilot:
        cli.error("Baseline evaluation requires a full run")
    scene = (args.scene or WORK / "van").resolve()
    out = (args.output or WORK / "runs" / (args.mode + ("-pilot" if args.pilot else ""))).resolve()
    repo = WORK / "3dgs" if baseline else RT
    step = 30000 if baseline else ((1000 if van else 1500) if args.pilot else 61000)
    train = ["train.py", "-s", str(scene), "-m", str(out), "-r", "4" if van else "2",
             "--eval", "--iterations", str(step)]
    render = ["render.py", "-m", str(out), "--iteration", str(step), "--skip_train"]
    if baseline:
        train += ["--save_iterations", "30000", "--port", "0"]
    else:
        if van:
            center, radius, axis = [-0.5, -1, 0.5], 2.5, [2, 1, 0]
        else:
            params = json.loads((WORK / "scope/scope.json").read_text())
            if Path(params["scene"]).resolve() != scene:
                cli.error("Run scope.py for this scene first")
            center, radius, axis = params["center"], params["radius"], params["axis"]
        train += ["--env_scope_center", *map(str, center), "--env_scope_radius", str(radius),
                  "--xyz_axis", *map(str, axis), "--init_until_iter", "700", "--norm_loss_from_iter", "700"]
        if args.pilot:
            train += ["--test_iterations", str(step+1)]
        elif not van:
            train += ["--test_iterations", "15000", "30000", "45000", "61000",
                      "--save_iterations", "15000", "30000", "45000"]
        render += ["--skip_mesh"]
    commands = [(repo, train), (repo, render)]
    if not args.pilot:
        commands.append((RT, ["metrics.py", "-m", str(out)]))
    for cwd, cmd in commands:
        print(f"[{cwd.name}] " + shlex.join(["python", "-u", *cmd]), flush=True)
    if not args.run:
        return
    from check_scene import check
    records = check(scene)
    expected = 30 if van else 25
    if len(records) != (238 if van else 200) or sum(r[1] == "test" for r in records) != expected:
        cli.error("Unexpected scene split")
    if baseline and not (args.reference / "results.json").is_file():
        cli.error("Run RT-Splatting first or provide --reference")
    out.mkdir(exist_ok=False, parents=True)
    (out / "commands.json").write_text(json.dumps(commands, default=str, indent=2))
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if baseline:
        env["PYTHONPATH"] = str(WORK / "raster")
    with (out / "run.log").open("w") as log:
        for cwd, cmd in commands:
            print(shlex.join(cmd), file=log, flush=True)
            subprocess.run([sys.executable, "-u", *cmd], env=env, cwd=cwd, check=True,
                           stdout=log, stderr=subprocess.STDOUT)
            if cmd == render:
                patterns = ["renders/*.png"] if baseline else [
                    "renders/*.png", "vis/specular_*.png", "vis/transmitted_*.png"]
                for pattern in patterns:
                    if len(list((out / f"test/ours_{step}").glob(pattern))) != expected:
                        raise RuntimeError(f"Check {pattern} under {out}")
                if baseline:
                    match_baseline(args.reference.resolve(), out)
    if not args.pilot:
        for name in ("results.json", "per_view.json"):
            if not json.loads((out / name).read_text()):
                raise ValueError(name)
    print("Results:", out)


if __name__ == "__main__":
    main()
