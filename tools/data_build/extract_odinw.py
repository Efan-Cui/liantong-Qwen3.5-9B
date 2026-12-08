"""Safely extract ODinW ZIPs alongside the archives (no downloads)."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import zipfile


def extract(archive, destination):
    destination = destination.resolve()
    if os.name == 'nt' and not str(destination).startswith('\\\\?\\'):
        destination = Path('\\\\?\\'+str(destination))
    with zipfile.ZipFile(archive) as bundle:
        members = bundle.infolist()
        for member in members:
            name = member.filename.replace('\\', '/')
            parts = PurePosixPath(name).parts
            if name.startswith('/') or '..' in parts or any(':' in part for part in parts):
                raise ValueError(f'Unsafe ZIP member: {name}')
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f'ZIP symlink is unsupported: {name}')
            (destination/name).resolve().relative_to(destination)
        for member in members:
            target = destination/member.filename.replace('\\', '/')
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                # Do not silently overwrite an existing extracted dataset.
                import zlib
                crc = 0
                with target.open('rb') as handle:
                    for chunk in iter(lambda: handle.read(1024*1024), b''):
                        crc = zlib.crc32(chunk, crc)
                if target.stat().st_size != member.file_size or crc != member.CRC:
                    raise FileExistsError(f'Existing extracted file differs: {target}')
                continue
            temp = target.with_name('.extract-'+hashlib.sha256(member.filename.encode()).hexdigest()[:20])
            with bundle.open(member) as src, temp.open('wb') as out:
                shutil.copyfileobj(src, out, length=1024*1024)
            temp.replace(target)
    return {'archive': archive.name, 'members': len(members),
            'uncompressed_bytes': sum(m.file_size for m in members)}


def main():
    default = Path(__file__).resolve().parents[3]/'qwen3.5/Datasets/ODinW-13/odinw_35'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=default)
    args = parser.parse_args()
    archives = sorted(args.root.glob('*.zip'))
    if not archives:
        raise FileNotFoundError(f'No ZIP archives in {args.root}')
    report = []
    for archive in archives:
        print(f'Extracting {archive.name}', flush=True)
        report.append(extract(archive, args.root))
    (args.root/'extraction_report.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(f'Extracted {len(archives)} archives', flush=True)


if __name__ == '__main__':
    main()
