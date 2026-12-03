#!/usr/bin/env python3
"""按来源清单下载 H2 与 Wuji Hand 的官方网格，并校验 SHA-256。"""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
WUJI = ROOT / 'models/wuji_hand2'
H2 = ROOT / 'models/h2'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_verified(path, data, expected):
    if sha(data) != expected:
        raise ValueError(f'SHA-256 校验失败：{path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_bytes(data)
    temporary.replace(path)


def valid_cache(path, expected):
    return path.is_file() and sha(path.read_bytes()) == expected


def download(url, path, expected):
    if not valid_cache(path, expected):
        with urlopen(url, timeout=120) as response:
            write_verified(path, response.read(), expected)


def main():
    hand = json.loads((WUJI / 'source_manifest.json').read_text())
    wheel = WUJI / 'cache' / Path(hand['wheel_url']).name
    if not all(valid_cache(WUJI / 'vendor' / item['path'], item['sha256']) for item in hand['files']):
        download(hand['wheel_url'], wheel, hand['wheel_sha256'])
        with ZipFile(wheel) as archive:
            for item in hand['files']:
                name = item['path']
                destination = WUJI / 'vendor' / name
                if not valid_cache(destination, item['sha256']):
                    data = archive.read('wuji_hand2_2_description/' + name)
                    write_verified(destination, data, item['sha256'])

    arm = json.loads((H2 / 'mesh_manifest.json').read_text())
    for item in arm:
        download(item['url'], ROOT / item['path'], item['sha256'])
    print(f'已校验 {len(arm)} 个 H2 文件与 {len(hand["files"])} 个 Wuji 文件。')


if __name__ == '__main__':
    main()
