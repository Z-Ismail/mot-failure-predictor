"""Downloads the published files and unpacks them, one folder per year."""

import shutil
import struct
import tempfile
import urllib.request
import zipfile
import zlib
from pathlib import Path
from typing import BinaryIO

from inflate64 import Inflater

from mot.sources import BASE_URL, ITEM_FILES, LOOKUP_FILES, RESULT_FILES, url_for


def _download(url: str, target: Path) -> None:
    with urllib.request.urlopen(url, timeout=120) as response, target.open("wb") as out:
        shutil.copyfileobj(response, out, 16 * 1024 * 1024)
        expected = int(response.headers["Content-Length"])
    if target.stat().st_size != expected:
        raise OSError(f"{url}: got {target.stat().st_size} of {expected} bytes")


DEFLATE64 = 9  # used by some of the older archives; the standard library can't read it
CHUNK = 16 * 1024 * 1024


def _is_data(name: str) -> bool:
    return name.lower().endswith(".csv") and not name.startswith("__MACOSX")


def _unpack(archive: Path, folder: Path) -> list[str]:
    """Copies the CSV members out by base name, so a member's own path is never used."""
    names = []
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            if not _is_data(member.filename):
                continue
            name = Path(member.filename).name
            with (folder / name).open("wb") as out:
                if member.compress_type == DEFLATE64:
                    _inflate64(archive, member, out)
                else:
                    with z.open(member) as src:
                        shutil.copyfileobj(src, out, CHUNK)
            names.append(name)
    return sorted(names)


def _inflate64(archive: Path, member: zipfile.ZipInfo, out: BinaryIO) -> None:
    """Unpacks one Deflate64 member, then checks its size and checksum as zipfile would."""
    with archive.open("rb") as f:
        f.seek(member.header_offset)
        header = f.read(30)
        # The name and extra field can differ in length from those in the zip's index.
        name_length, extra_length = struct.unpack("<HH", header[26:30])
        f.seek(name_length + extra_length, 1)
        inflater, left, size, checksum = Inflater(), member.compress_size, 0, 0
        while left:
            packed = f.read(min(left, 1024 * 1024))
            if not packed:
                raise OSError(f"{member.filename}: archive ends early")
            left -= len(packed)
            data = inflater.inflate(packed)
            size += len(data)
            checksum = zlib.crc32(data, checksum)
            out.write(data)
    if size != member.file_size or checksum != member.CRC:
        raise OSError(f"{member.filename}: unpacked data doesn't match the archive")


def fetch_year(root: str, kind: str, year: int, scratch: str | None = None) -> list[str]:
    files = {"results": RESULT_FILES, "items": ITEM_FILES}[kind]
    folder = Path(root) / kind / str(year)
    done = folder / "_complete"
    if done.exists():
        return sorted(p.name for p in folder.glob("*.csv"))
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        archive = Path(tmp) / "download.zip"
        _download(url_for(files[year], year), archive)
        names = _unpack(archive, folder)
    # Written last, so a stopped download is started again rather than half used.
    done.write_text("\n".join(names))
    return names


def fetch_lookups(root: str) -> None:
    for name, file in LOOKUP_FILES.items():
        folder = Path(root) / "lookups"
        folder.mkdir(parents=True, exist_ok=True)
        _download(f"{BASE_URL}/{file}", folder / f"{name}.csv")
