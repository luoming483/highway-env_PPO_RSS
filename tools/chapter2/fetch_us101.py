"""Download or check the three pinned, smoothed US-101 archives."""
import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

DIRECTORY = Path(__file__).resolve().parents[2] / "data/raw/ngsim_us101"
REVISION = "cc1531ca4790061462d3d637bb0d0ee40c6c93d4"
BASE = ("https://raw.githubusercontent.com/Rim-El-Ballouli/"
        f"NGSIM-US-101-trajectory-dataset-smoothing/{REVISION}/smoothed-dataset/window-11")
ARCHIVES = {
    "0750_0805": (59637793, "f645449ba6cbaf74e5df462a6dea77f8f47e40ba"),
    "0805_0820": (58704214, "10eb0380e0274dd2d793618fff3899b12833826c"),
    "0820_0835": (58758229, "7869e9c09d9aa3dcb5b3633334ee9864f6458b9c"),
}


def check(path, size, digest):
    h = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    if path.stat().st_size != size or h.hexdigest() != digest:
        raise ValueError(f"Git blob mismatch for {path}")


def acquire(directory=DIRECTORY, *, download=False):
    paths = {}
    for period, (size, digest) in ARCHIVES.items():
        path = directory / f"{period}_us101_smoothed_11_.zip"
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"{path} missing. Run python -m tools.chapter2.fetch_us101")
            directory.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=directory, delete=False) as tmp:
                scratch = Path(tmp.name)
            try:
                with urlopen(f"{BASE}/{path.name}", timeout=180) as source, scratch.open("wb") as out:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        out.write(block)
                check(scratch, size, digest)
                path.hardlink_to(scratch)
            finally:
                scratch.unlink(missing_ok=True)
        check(path, size, digest)
        paths[period] = path
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    for file in acquire(download=not parser.parse_args().check).values():
        print("OK", file)
