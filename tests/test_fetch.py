import zipfile

import pytest

from mot import fetch

TEXT = "".join(f"{i}|{i * 7919 % 1000}\n" for i in range(5_000))


def archive(path, method_byte=None):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("folder/tests.csv", TEXT)
        z.writestr("__MACOSX/folder/._tests.csv", "junk")
    if method_byte is not None:
        # Deflate64 reads short matches exactly as Deflate does, so changing the label is enough.
        data = bytearray(path.read_bytes())
        for signature, offset in ((b"PK\x03\x04", 8), (b"PK\x01\x02", 10)):
            at = data.find(signature)
            while at != -1:
                data[at + offset] = method_byte
                at = data.find(signature, at + 4)
        path.write_bytes(data)
    return path


@pytest.mark.parametrize("method_byte", [None, fetch.DEFLATE64])
def test_unpacks_both_kinds_of_archive(tmp_path, method_byte):
    folder = tmp_path / "out"
    folder.mkdir()
    names = fetch._unpack(archive(tmp_path / "a.zip", method_byte), folder)
    assert names == ["tests.csv"]
    assert [p.name for p in folder.iterdir()] == ["tests.csv"]
    assert (folder / "tests.csv").read_text() == TEXT


def test_damaged_data_is_refused(tmp_path):
    path = archive(tmp_path / "a.zip", fetch.DEFLATE64)
    data = bytearray(path.read_bytes())
    at = data.find(b"PK\x01\x02") + 16  # the checksum in the zip's index
    data[at] ^= 0xFF
    path.write_bytes(data)
    with pytest.raises(OSError, match="doesn't match"):
        fetch._unpack(path, tmp_path)


def test_a_stopped_download_is_started_again(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "_download", lambda url, target: archive(target))
    folder = tmp_path / "results" / "2023"
    folder.mkdir(parents=True)
    (folder / "tests.csv").write_text("half")
    assert fetch.fetch_year(str(tmp_path), "results", 2023) == ["tests.csv"]
    assert (folder / "tests.csv").read_text() == TEXT
