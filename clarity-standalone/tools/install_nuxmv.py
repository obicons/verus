#!/usr/bin/env python3
"""Install the checksum-pinned official nuXmv release for this platform into this checkout
(tools/nuxmv/manifest.json: one release per platform.system()-platform.machine())."""
import hashlib
import json
from pathlib import Path
import platform
import shutil
import tarfile
import tempfile
import urllib.request


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def install(destination=None,manifest_path=None):
    root=Path(__file__).resolve().parent/'nuxmv'
    releases=json.loads(Path(manifest_path or root/'manifest.json').read_text())['releases']
    key=f'{platform.system()}-{platform.machine()}'
    if key not in releases:
        raise RuntimeError(f'no pinned nuXmv release for {key} (pinned: {", ".join(releases)})')
    manifest=releases[key]
    destination=Path(destination) if destination is not None else root
    if all((destination/item['destination']).is_file() and
           digest(destination/item['destination'])==item['sha256'] for item in manifest['files']):
        print('nuXmv 2.2.0: installed files match the pinned release')
        return
    destination.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='nuxmv-',dir=destination) as temporary:
        archive=Path(temporary)/'release.tar.xz'
        print('Downloading official nuXmv 2.2.0 into tools/nuxmv',flush=True)
        with urllib.request.urlopen(manifest['url'],timeout=120) as response,archive.open('wb') as stream:
            shutil.copyfileobj(response,stream)
        if digest(archive)!=manifest['sha256']:
            raise RuntimeError('nuXmv archive checksum mismatch; installation stopped')
        with tarfile.open(archive,'r:xz') as source:
            for item in manifest['files']:
                # Copy only explicit release members, without extracting paths.
                target=destination/item['destination']
                staged=Path(temporary)/Path(item['destination']).name
                with source.extractfile(item['member']) as stream,staged.open('wb') as output:
                    shutil.copyfileobj(stream,output)
                if digest(staged)!=item['sha256']:
                    raise RuntimeError('nuXmv member checksum mismatch: '+item['member'])
                target.parent.mkdir(parents=True,exist_ok=True)
                staged.replace(target)
                target.chmod(0o755 if item['destination']=='libexec/nuXmv' else 0o644)
    print('nuXmv 2.2.0: executable and required libraries installed and verified')


if __name__=='__main__':
    install()
