"""Downloads the published files and unpacks them, one folder per year."""

import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from mot.sources import BASE_URL, ITEM_FILES, LOOKUP_FILES, RESULT_FILES


def _download(url: str, target: Path) -> None:
    with urllib.request.urlopen(url, timeout=120) as response, target.open("wb") as out:
        shutil.copyfileobj(response, out, 16 * 1024 * 1024)
        expected = int(response.headers["Content-Length"])
    if target.stat().st_size != expected:
        raise OSError(f"{url}: got {target.stat().st_size} of {expected} bytes")


def _unpack(archive: Path, folder: Path) -> list[str]:
    """Copies the CSV members out by base name, so a member's own path is never used."""
    names = []
    with zipfile.ZipFile(archive) as z:
        members = [
            m
            for m in z.infolist()
            if m.filename.lower().endswith(".csv") and not m.filename.startswith("__MACOSX")
        ]
        for member in members:
            name = Path(member.filename).name
            with z.open(member) as src, (folder / name).open("wb") as out:
                shutil.copyfileobj(src, out, 16 * 1024 * 1024)
            names.append(name)
    return names


def fetch_year(root: str, kind: str, year: int, scratch: str | None = None) -> list[str]:
    files = {"results": RESULT_FILES, "items": ITEM_FILES}[kind]
    folder = Path(root) / kind / str(year)
    done = folder / "_complete"
    if done.exists():
        return sorted(p.name for p in folder.glob("*.csv"))
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        archive = Path(tmp) / "download.zip"
        _download(f"{BASE_URL}/{files[year]}", archive)
        names = _unpack(archive, folder)
    # Written last, so a stopped download is started again rather than half used.
    done.write_text("\n".join(names))
    return names


def fetch_lookups(root: str) -> None:
    for name, file in LOOKUP_FILES.items():
        folder = Path(root) / "lookups"
        folder.mkdir(parents=True, exist_ok=True)
        _download(f"{BASE_URL}/{file}", folder / f"{name}.csv")
