"""Build a single-file offline viewer from the upstream test render directory."""
import argparse
import base64
import io
import json
from pathlib import Path
from PIL import Image

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("run", type=Path)
cli.add_argument("html", type=Path)
args = cli.parse_args()
test = args.run / "test/ours_61000"
frames = sorted((test / "renders").glob("*.png"))
if len(frames) not in (25, 30):
    cli.error("Expect 25 Showcase or 30 Van renders")
if args.html.suffix != ".html" or args.html.exists():
    cli.error("Choose a new .html path")
data = []
size = None
for f in frames:
    item = {"id": f.stem}
    for key, prefix in (("full","renders/"), ("photo","gt/"), ("spec","vis/specular_"),
                        ("tran","vis/transmitted_"), ("weight","vis/reflectance_")):
        path = test / (prefix + f.name)
        with Image.open(path) as image:
            size = size or image.size
            if image.size != size:
                raise ValueError(f"Image size mismatch in {path}")
            if key == "full":
                thumb = image.convert("RGB")
                thumb.thumbnail((158, 120))
                buf = io.BytesIO()
                thumb.save(buf, "JPEG", quality=85)
                item["thumb"] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        item[key] = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
    data.append(item)
template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
page = (template.replace("__WIDTH__", str(size[0])).replace("__HEIGHT__", str(size[1]))
        .replace("__TITLE__", "Van" if len(data) == 30 else "Glass showcase")
        .replace("__COUNT__", str(len(data))).replace("/*DATA*/", json.dumps(data).replace("<", r"\u003c")))
args.html.parent.mkdir(parents=True, exist_ok=True)
args.html.write_text(page, encoding="utf8")
print(args.html, len(data), "views")
