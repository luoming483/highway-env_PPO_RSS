"""Extract the Windows 0.9.16 runtime from a local official CARLA ZIP."""
import hashlib
from pathlib import Path
import zipfile

BASE = Path(__file__).resolve().parents[2]/'runs/extension/carla'


def main():
    archive = BASE/'CARLA_0.9.16.zip'
    target = BASE/'server'
    with archive.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    print(archive.name, digest, flush=True)
    with zipfile.ZipFile(archive) as z:
        members = [e for e in z.infolist() if e.filename.startswith(('Engine/', 'CarlaUE4/'))
                   and not e.filename.lower().endswith('.pdb')]
        z.getinfo('CarlaUE4/Binaries/Win64/CarlaUE4-Win64-Shipping.exe')
        z.getinfo('CarlaUE4/Content/Carla/Maps/Town02.umap')
        for entry in members:
            if not (target/entry.filename).resolve().is_relative_to(target.resolve()):
                raise ValueError(entry.filename)
        target.mkdir(exist_ok=False)
        for i, entry in enumerate(members):
            z.extract(entry, target)
            if i % 5000 == 0:
                print(i, len(members), flush=True)
    (BASE/'server.sha256').write_text(f'{digest}  {archive.name}\n', encoding='utf8')


if __name__ == '__main__':
    main()
