"""Acquire Bosch HEE with pinned digests. Keep raw files out of the chapter tables."""
import hashlib
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from adapters.hee import SHA256
from tools.extension.hee_transfer import MAP_SHA

REV = '94ccbda4440b44c1ea2bcbaa5e75992d583b9e9a'
DIR = Path(__file__).resolve().parents[2]/'data/raw/hee'
FILES = {'README.md':'7af361a5b5dd587d2dddea07346f04bf560696fe9b5bd11dda0f834995ff5e61',
         'LICENSE.txt':'3b2890eacd851373001c4a14623458e3adaf1b1967939aa9c38a318e28d61c00',
         'map.kml':MAP_SHA, 'objectposition.csv':SHA256}


def verify(path, expected):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError(f"Unexpected data at {path}")


def main():
    DIR.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        path = DIR/name
        if path.exists():
            verify(path, expected)
        else:
            host = 'media.githubusercontent.com/media' if name.endswith('.csv') else 'raw.githubusercontent.com'
            url = f'https://{host}/boschresearch/hee_dataset/{REV}/{name}'
            tmp = NamedTemporaryFile(dir=DIR, delete=False)
            try:
                with tmp, urlopen(url, timeout=120) as source:
                    shutil.copyfileobj(source, tmp)
                verify(Path(tmp.name), expected)
                Path(tmp.name).rename(path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
        print(name, 'verified')


if __name__ == '__main__':
    main()
