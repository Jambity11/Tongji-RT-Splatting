"""Recompute all six means and paired masked PSNR gains without GPU dependencies."""
import argparse
from pathlib import Path
import json
import math
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("PSNR", "SSIM", "LPIPS", "Masked PSNR", "Masked SSIM", "Masked LPIPS")


def scores(prefix, run, step, expected):
    def load(kind):
        path = (run / f"{kind}.json" if run else
                ROOT / "metrics" / f"{prefix}_{kind}.json")
        return json.loads(path.read_text(encoding="utf-8"))[f"ours_{step}"]

    summary, views = load("results"), load("per_view")
    keys = {f"{i:05d}.png" for i in range(expected)}
    values = []
    for name in METRICS:
        # The upstream evaluator skips empty masks, then zips scores with unfiltered
        # names. Only use the aggregate for Van, never a per-image masked pairing.
        masked_van = prefix == "van" and name.startswith("Masked ")
        if masked_van:
            count = len(views[name])
            if count != 29 or not set(views[name]).issubset(keys):
                raise ValueError(f"{prefix}: expected 29 valid masks for {name}, got {count}")
        elif set(views[name]) != keys:
            raise ValueError(f"{prefix}: unexpected view IDs in {name}")
        value = mean(views[name].values())
        if not math.isclose(value, summary[name], rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"{prefix}: {name} differs from results.json")
        values.append(f"{value:.4f}")
    print(f"{prefix:15} {expected:3}  " + "  ".join(values))
    if prefix == "van":
        print("Van: 30 full images / 29 nonempty masks. Use masked means only.")
    return views["Masked PSNR"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("van", "rt", "baseline"):
        p.add_argument("--" + option, type=Path, help="Run directory with results.json and per_view.json")
    args = p.parse_args()
    if bool(args.rt) != bool(args.baseline):
        p.error("Supply both --rt and --baseline for a new paired comparison.")
    print("Scene             N  " + "  ".join(METRICS))
    if args.van or not args.rt:
        scores("van", args.van, 61000, 30)
    if args.van and not args.rt:
        return
    rt = scores("showcase_rt", args.rt, 61000, 25)
    gs = scores("showcase_3dgs", args.baseline, 30000, 25)
    if args.rt:
        def order(run):
            return [v["img_name"] for v in json.loads((run/"cameras.json").read_text())][:25]
        if order(args.rt) != order(args.baseline):
            raise ValueError("Camera order differs between runs")
    delta = {name: rt[name] - gs[name] for name in rt}
    best = max(delta, key=delta.get)
    print(f"Masked PSNR: {sum(x > 0 for x in delta.values())}/25 improved, "
          f"mean {mean(delta.values()):+.4f} dB, largest {delta[best]:+.2f} dB ({best})")


if __name__ == "__main__":
    main()
