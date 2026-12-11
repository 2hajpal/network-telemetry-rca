"""Download and verify the dataset and checkpoints for this release."""
import argparse
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
TAG = 'v1.0.0'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', help='GitHub owner/repository (if using a source ZIP)')
    args = parser.parse_args()
    remote = args.repo or subprocess.check_output(
        ['git', '-C', str(ROOT), 'remote', 'get-url', 'origin'], text=True).strip()
    remote = re.sub(r'^(https://github\.com/|git@github\.com:|ssh://git@github\.com/)', '', remote)
    slug = remote.removesuffix('.git')
    if not re.fullmatch(r'[\w.-]+/[\w.-]+', slug):
        parser.error('Use --repo OWNER/REPOSITORY')
    for line in (ROOT / 'SHA256SUMS').read_text().splitlines():
        expected, name = line.split()
        dirname = name.split('-')[0]
        dest = ROOT / dirname
        if dest.exists():
            if (dest / '.release-sha256').is_file() and (dest / '.release-sha256').read_text() == expected:
                continue
            raise FileExistsError(f'{dest} already exists; move it aside before fetching')
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            temp = Path(tmp)
            archive = temp / name
            digest = hashlib.sha256()
            print('Downloading', name, flush=True)
            with urlopen(f'https://github.com/{slug}/releases/download/{TAG}/{name}') as src, archive.open('wb') as out:
                for block in iter(lambda: src.read(1024**2), b''):
                    digest.update(block)
                    out.write(block)
            if digest.hexdigest() != expected:
                raise ValueError(f'Checksum mismatch: {name}')
            with tarfile.open(archive) as tar:
                for member in tar:
                    path = Path(member.name)
                    if not member.isfile() or path.is_absolute() or '..' in path.parts or path.parts[0] != dirname:
                        raise ValueError(f'Unexpected archive member: {path}')
                    target = temp / path
                    target.parent.mkdir(exist_ok=True, parents=True)
                    with tar.extractfile(member) as src, target.open('xb') as out:
                        shutil.copyfileobj(src, out)
            (temp / dirname / '.release-sha256').write_text(expected)
            (temp / dirname).rename(dest)
        print('Ready:', dirname)


if __name__ == '__main__':
    main()
