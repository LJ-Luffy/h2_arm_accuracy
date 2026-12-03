#!/usr/bin/env python3
"""Fetch pinned official assets, verify SHA256 before extracting; stdlib only."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'assets/wuji_hand2'
VERSION = '2026.11.26'
WHEEL = f'wuji_hand2_2_description-{VERSION}-py3-none-any.whl'
SHA256 = '29deec087a2462e96efb8c7534cd24e4960454051562f441c34cb726644a563a'
URL = ('https://files.pythonhosted.org/packages/64/c6/'
       'f7525af0dc43ed8fcc4c4ee7d96c05bea87c82a688d7903fd1fcc37e599c/' + WHEEL)
WUJI_REF = '4feaeb69bac8e06325b090abfbb3d784a5a9194a'
H2_REF = '2ded279cfb3207d410b1ade88303e1a8971b0ac3'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def download(url, path, checksum):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and sha(path.read_bytes()) == checksum:
        return
    with urllib.request.urlopen(url, timeout=120) as response:
        data = response.read()
    if sha(data) != checksum:
        raise ValueError(f'SHA256 mismatch: {url}')
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)


def fetch():
    wheel = DEST / 'cache' / WHEEL
    download(URL, wheel, SHA256)
    with zipfile.ZipFile(wheel) as z:
        prefix = 'wuji_hand2_2_description/'
        manifest = json.loads(z.read(prefix + 'manifest.json'))
        digest = sha(''.join(f"{f['sha256']}  {f['path']}\n" for f in manifest['files']).encode())
        if digest != manifest['digest']:
            raise ValueError('Invalid upstream manifest digest')
        selected = []
        for item in manifest['files']:
            rel = PurePosixPath(item['path'])
            if rel.is_absolute() or '..' in rel.parts:
                raise ValueError('Unsafe archive path')
            # Bare right hand only. Other variants and USD are intentionally not extracted.
            if not (str(rel) in ('urdf/right.urdf', 'mjcf/right.xml') or
                    str(rel).startswith('meshes/right/')):
                continue
            data = z.read(prefix + str(rel))
            if sha(data) != item['sha256']:
                raise ValueError(f'Corrupt asset: {rel}')
            target = DEST / 'vendor' / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            selected.append(item)
        license_name = f'wuji_hand2_2_description-{VERSION}.dist-info/licenses/LICENSE'
        (DEST / 'LICENSE').write_bytes(z.read(license_name))
        # Small text snapshots allow offline builds, without downloading a 29 MB wheel.
        for source in ('urdf/right.urdf', 'mjcf/right.xml'):
            target = DEST / 'source' / Path(source).name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(prefix + source))
        provenance = dict(package=manifest['package'], version=VERSION, wheel_url=URL,
                          wheel_sha256=SHA256, upstream_manifest_digest=digest,
                          github_ref=WUJI_REF, files=selected)
        (DEST / 'source_manifest.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(f'Verified {len(selected)} right-hand assets from {WHEEL}')


def fetch_extras():
    # This lock includes exact URLs + hashes, never unpinned branch downloads.
    lock = json.loads((DEST / 'external_assets.json').read_text())
    for item in lock:
        download(item['url'], ROOT / item['path'], item['sha256'])
    print(f'Verified {len(lock)} H2 meshes / mechanical drawings')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extras', action='store_true', help='also fetch locked H2 meshes and drawings')
    args = parser.parse_args()
    fetch()
    if args.extras:
        fetch_extras()


if __name__ == '__main__':
    main()
