"""Extract just the three Van inputs, leaving the source archive untouched."""
from pathlib import Path, PurePosixPath
import shutil
import zipfile

work = Path(__file__).resolve().parents[1] / "work"
with zipfile.ZipFile(work / "cache/rt-splatting.zip") as archive:
    for entry in archive.infolist():
        parts = PurePosixPath(entry.filename).parts
        if entry.is_dir() or parts[:2] != ("rt-splatting", "van") or ".." in parts:
            continue
        if parts[2] not in {"images", "sparse", "transparent_masks"}:
            continue
        path = work.joinpath(*parts[1:])
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if path.stat().st_size != entry.file_size:
                raise ValueError(f"Incomplete previous extraction at {path}")
            continue
        with archive.open(entry) as source, path.open("xb") as dest:
            shutil.copyfileobj(source, dest)
